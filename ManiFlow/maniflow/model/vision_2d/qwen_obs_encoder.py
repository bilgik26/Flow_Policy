import torch
from PIL import Image
from termcolor import cprint

from maniflow.model.common.module_attr_mixin import ModuleAttrMixin


class QwenObsEncoder(ModuleAttrMixin):
    """
    Joint image+text observation encoder built on Qwen3.5's natively
    multimodal backbone (https://qwen.ai/blog?id=qwen3.5), replacing the
    separate R3M (vision) + T5 (language) encoders used elsewhere in this
    repo (see timm_obs_encoder.py / model/diffusion/ditx.py's
    load_T5_encoder). All RGB camera views for one observation timestep are
    fused with the task-language instruction (obs_dict['task_name']) into a
    single Qwen forward pass; the resulting joint embedding is concatenated
    with the per-timestep low_dim (proprio) features across the n_obs_steps
    window, exactly like TimmObsEncoder does. This keeps the same
    forward(obs_dict) -> (B, D) / output_shape() contract, so it plugs in as
    a drop-in obs_encoder (see maniflow/policy/maniflow_image_policy.py,
    which reads obs_encoder.output_shape() and always treats the result as
    one flat global-conditioning vector when obs_as_global_cond=true).

    Assumes rgb input: B,T,C,H,W, already scaled to [-1, 1] (see
    maniflow/dataset/libero_dataset.py's get_image_range_normalizer, applied
    by the policy's LinearNormalizer before this encoder ever sees the
    tensors). Assumes low_dim input: B,T,D. Assumes obs_dict['task_name'] is
    a (B,)-length list of instruction strings (see libero_dataset.py /
    libero_runner.py).
    """

    def __init__(self,
            shape_meta: dict,
            model_name: str = "Qwen/Qwen3.5-0.8B",
            pretrained: bool = True,
            frozen: bool = True,
        ):
        super().__init__()
        from transformers import AutoProcessor, Qwen3_5Model

        assert pretrained, "QwenObsEncoder only supports loading pretrained Qwen3.5 weights"
        self.processor = AutoProcessor.from_pretrained(model_name)
        # Last-token pooling below (attention_mask.sum(dim=1) - 1) assumes
        # right-padding, i.e. real tokens first: force it regardless of the
        # tokenizer's own default (generation-oriented tokenizers often
        # default to left-padding).
        self.processor.tokenizer.padding_side = 'right'
        self.model = Qwen3_5Model.from_pretrained(model_name)
        self.hidden_size = self.model.config.text_config.hidden_size

        self.frozen = frozen
        if frozen:
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad = False

        self.shape_meta = shape_meta
        rgb_keys = []
        low_dim_keys = []
        key_shape_map = dict()
        for key, attr in shape_meta['obs'].items():
            key_shape_map[key] = tuple(attr['shape'])
            obs_type = attr.get('type', 'low_dim')
            if obs_type == 'rgb':
                rgb_keys.append(key)
            elif obs_type == 'low_dim':
                if not attr.get('ignore_by_policy', False):
                    low_dim_keys.append(key)
        self.rgb_keys = sorted(rgb_keys)
        self.low_dim_keys = sorted(low_dim_keys)
        self.key_shape_map = key_shape_map

        cprint(f"[QwenObsEncoder] Loaded {model_name} (pretrained={pretrained}, frozen={frozen}), "
               f"hidden_size={self.hidden_size}, rgb_keys={self.rgb_keys}, low_dim_keys={self.low_dim_keys}",
               'green')

    def _to_pil(self, img: torch.Tensor) -> Image.Image:
        # img: (C, H, W) float tensor in [-1, 1] -> uint8 HWC PIL image for
        # Qwen's own image processor (which does its own resize/normalize).
        img = ((img + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)
        return Image.fromarray(img.permute(1, 2, 0).cpu().numpy())

    def encode_batch(self, images_per_sample, instructions) -> torch.Tensor:
        """
        Run the actual Qwen forward pass: one joint image+text embedding per
        sample. Shared by forward()'s live path below and by
        scripts/precompute_qwen_embeddings.py, so the offline cache is
        computed with exactly the same code the live path runs.

        images_per_sample: length-N list, one list of PIL images (one per
            camera view, in self.rgb_keys order) per sample.
        instructions: length-N list of instruction strings.
        returns: (N, hidden_size) float32, the last real token's hidden state.
        """
        messages = [
            [{
                "role": "user",
                "content": [{"type": "image", "image": img} for img in images]
                           + [{"type": "text", "text": instruction}],
            }]
            for images, instruction in zip(images_per_sample, instructions)
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        ).to(self.device)

        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            hidden = self.model(**inputs, use_cache=False).last_hidden_state  # (N, L, hidden_size)

        last = inputs["attention_mask"].sum(dim=1) - 1
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), last].float()

    def train(self, mode: bool = True):
        # policy.train() recurses into every submodule; keep a frozen
        # backbone in eval mode so live and cached embeddings stay the same.
        super().train(mode)
        if self.frozen:
            self.model.eval()
        return self

    def forward(self, obs_dict):
        if "qwen_embed" in obs_dict:
            # Precomputed by scripts/precompute_qwen_embeddings.py (dataset
            # built with use_qwen_embed_cache=True): skip Qwen entirely.
            embed = obs_dict["qwen_embed"].to(self.device)  # (B, T, hidden_size)
            B, T = embed.shape[:2]
        else:
            B, T = obs_dict[self.rgb_keys[0]].shape[:2]
            images_per_sample = [
                [self._to_pil(obs_dict[key][b, t]) for key in self.rgb_keys]
                for b in range(B) for t in range(T)
            ]
            instructions = [obs_dict["task_name"][b] for b in range(B) for _ in range(T)]
            embed = self.encode_batch(images_per_sample, instructions)
        features = [embed.reshape(B, -1)]

        for key in self.low_dim_keys:
            data = obs_dict[key].to(self.device)
            assert data.shape == (B, T, *self.key_shape_map[key])
            features.append(data.reshape(B, -1))

        return torch.cat(features, dim=-1)

    def output_shape(self):
        # Computed from shape_meta rather than by running an example through
        # forward() (as TimmObsEncoder does), which would cost a Qwen pass.
        obs_meta = self.shape_meta["obs"]
        dim = obs_meta[self.rgb_keys[0]]["horizon"] * self.hidden_size
        for key in self.low_dim_keys:
            dim += obs_meta[key]["horizon"] * torch.Size(self.key_shape_map[key]).numel()
        return torch.Size([1, dim])
