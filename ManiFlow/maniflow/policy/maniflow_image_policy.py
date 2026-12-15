from typing import Dict, Tuple
import torch
import torch.nn.functional as F
from einops import reduce
from termcolor import cprint

from maniflow.model.common.normalizer import LinearNormalizer
from maniflow.policy.base_policy import BasePolicy
from maniflow.common.pytorch_util import dict_apply
from maniflow.common.model_util import print_params
from maniflow.model.vision_2d.timm_obs_encoder import TimmObsEncoder
from maniflow.model.diffusion.ditx import DiTX
from maniflow.model.common.sample_util import *
from maniflow.model.diffusion.sra_mask import build_group_mask, mix_group_values, normalize_mask_ratios

class ManiFlowTransformerImagePolicy(BasePolicy):
    def __init__(self, 
             shape_meta: dict,
            horizon, 
            n_action_steps, 
            n_obs_steps,
            num_inference_steps=None,
            obs_as_global_cond=True,
            diffusion_timestep_embed_dim=256,
            diffusion_target_t_embed_dim=256,
            visual_cond_len=1024,
            n_layer=3,
            n_head=4,
            n_emb=256,
            qkv_bias=False,
            qk_norm=False,
            block_type="DiTX",
            # Action patchify: group `action_patch_size` consecutive action-horizon
            # steps into one DiTX transformer token, (B,T,action_dim) ->
            # (B,T/action_patch_size,action_dim*action_patch_size), expanded back
            # after the model's final layer (see DiTX.forward). `horizon` must be
            # divisible by this value. 1 (default) = no patching.
            action_patch_size=1,
            obs_encoder: TimmObsEncoder = None,
            language_conditioned=False,
            # consistency flow training parameters
            use_consistency=True,
            flow_batch_ratio=0.75,
            consistency_batch_ratio=0.25,
            denoise_timesteps=10,
            sample_t_mode_flow="beta",
            sample_t_mode_consistency="discrete",
            sample_dt_mode_consistency="uniform",
            sample_target_t_mode="relative", # relative, absolute
            # SRA (Self-Representation Alignment) parameters
            use_sra=False,
            sra_block_out_s=4,
            sra_block_out_t=8,
            sra_t_max=0.2,
            sra_loss_weight=1.0,
            # SRA/DiT-SRA's train.py always down-weights the align loss
            # relative to the main loss and decays it further as training
            # progresses ("we dynamically adjust the weight of align loss to
            # make two losses at the same scale"). Its constants (base_scale
            # 0.4, decay starting at epoch 149, decaying over 1000 epochs)
            # are tuned for its own 801-epoch ImageNet schedule; here they are
            # expressed as *fractions* of this run's num_epochs so the same
            # proportions apply regardless of how long training runs.
            # Set sra_weight_schedule=False to disable this epoch-based decay
            # and use the flat sra_loss_weight for every step instead.
            sra_weight_schedule=True,
            sra_weight_base_scale=0.4,
            sra_weight_decay_start_frac=149 / 801,
            sra_weight_decay_span_frac=1000 / 801,
            # SRA/DTS/AS (SRA/SiT-SRA_DTS_AS) extensions: mixing multiple noise
            # levels into one action-horizon sequence via a token-group mask,
            # with dual-time scheduling (DTS) and attention separation (AS).
            # Defaults reproduce the plain-SRA behavior above exactly
            # (sra_mask_ratio normalizes to a single group => masking is a
            # no-op, see maniflow.model.diffusion.sra_mask.normalize_mask_ratios).
            sra_mask_ratio=1.0,
            sra_dual_time_scheduling=False,
            sra_attention_separation=False,
            sra_teacher_mask=False,
            sra_full_sample_prob=0.0,
            sra_teacher_t="sra",
            sra_loss_type="sml1",
            # Horizon-axis shift for the alignment loss: student_repr[:, t] is
            # normally aligned with teacher_repr[:, t] (same action-chunk
            # position). Setting this to a positive integer instead aligns
            # student_repr[:, t] with teacher_repr[:, t + shift], i.e. the
            # student's representation at horizon position t is pushed toward
            # the teacher's representation `shift` action-chunk steps ahead.
            # 0 (default) reproduces the original same-position alignment.
            sra_teacher_horizon_shift=0,
            # Inter-chunk counterpart to sra_teacher_horizon_shift's intra-chunk
            # (same window) position shift: 0 (default) keeps the teacher on the
            # *same* observation/action window as the student (current
            # behavior). N > 0 has the teacher instead see a window whose start
            # is N raw timesteps later in the same episode ("obs_shifted"/
            # "action_shifted" in the batch, produced by the dataset when its
            # own sra_teacher_chunk_shift_steps is set to the same N — see
            # LiberoImageDataset). Composes freely with sra_teacher_horizon_shift,
            # which is then applied as a further position shift *within* this
            # already time-shifted teacher window.
            sra_teacher_chunk_shift_steps=0,
            **kwargs):
        super().__init__()

        # parse shape_meta
        action_shape = shape_meta['action']['shape']
        self.action_shape = action_shape
        if len(action_shape) == 1:
            action_dim = action_shape[0]
        elif len(action_shape) == 2: # use multiple hands
            action_dim = action_shape[0] * action_shape[1]
        else:
            raise NotImplementedError(f"Unsupported action shape {action_shape}")
            
        obs_shape_meta = shape_meta['obs']
        obs_dict = dict_apply(obs_shape_meta, lambda x: x['shape'])
        
        # create ManiFlow model
        obs_feature_dim = obs_encoder.output_shape()[-1]
        input_dim = action_dim + obs_feature_dim
        global_cond_dim = None
        if obs_as_global_cond:
            input_dim = action_dim
            global_cond_dim = obs_feature_dim

     
        cprint(f"[ManiFlowTransformerPointcloudPolicy] Using DiTX model", "red")
        model = DiTX(
            input_dim=input_dim,
            output_dim=action_dim,
            horizon=horizon,
            n_obs_steps=n_obs_steps,
            cond_dim=global_cond_dim,
            visual_cond_len=visual_cond_len,
            diffusion_timestep_embed_dim=diffusion_timestep_embed_dim,
            diffusion_target_t_embed_dim=diffusion_target_t_embed_dim,
            n_layer=n_layer,
            n_head=n_head,
            n_emb=n_emb,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            block_type=block_type,
            language_conditioned=language_conditioned,
            use_sra=use_sra,
            attention_separation=sra_attention_separation,
            patch_size=action_patch_size,
        )

        self.obs_encoder = obs_encoder
        self.model = model

        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.action_patch_size = action_patch_size
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_global_cond = obs_as_global_cond
        self.language_conditioned = language_conditioned
        self.kwargs = kwargs

        self.num_inference_steps = num_inference_steps
        self.use_consistency = use_consistency
        self.flow_batch_ratio = flow_batch_ratio
        self.consistency_batch_ratio = consistency_batch_ratio
        if use_consistency:
            assert flow_batch_ratio + consistency_batch_ratio == 1.0, "Sum of batch ratios should be equal to 1.0"
        self.denoise_timesteps = denoise_timesteps
        self.sample_t_mode_flow = sample_t_mode_flow
        self.sample_t_mode_consistency = sample_t_mode_consistency
        self.sample_dt_mode_consistency = sample_dt_mode_consistency
        self.sample_target_t_mode = sample_target_t_mode
        assert self.sample_target_t_mode in ["absolute", "relative"], "sample_target_t_mode must be either 'absolute' or 'relative'"
        self.use_sra = use_sra
        self.sra_block_out_s = sra_block_out_s
        self.sra_block_out_t = sra_block_out_t
        self.sra_t_max = sra_t_max
        self.sra_loss_weight = sra_loss_weight
        self.sra_weight_schedule = sra_weight_schedule
        self.sra_weight_base_scale = sra_weight_base_scale
        self.sra_weight_decay_start_frac = sra_weight_decay_start_frac
        self.sra_weight_decay_span_frac = sra_weight_decay_span_frac

        # SRA/DTS/AS extensions
        self.sra_mask_ratio = normalize_mask_ratios(sra_mask_ratio)
        self.sra_num_mask_groups = len(self.sra_mask_ratio)
        self.sra_dual_time_scheduling = sra_dual_time_scheduling
        self.sra_attention_separation = sra_attention_separation
        self.sra_teacher_mask = sra_teacher_mask
        self.sra_full_sample_prob = sra_full_sample_prob
        self.sra_teacher_t = sra_teacher_t
        self.sra_loss_type = sra_loss_type
        # student_repr/teacher_repr live on the DiTX *token* axis, which is
        # num_action_patches (= horizon // action_patch_size) once patchify
        # is active, not the raw horizon -- see _sra_align_loss.
        num_action_patches = horizon // action_patch_size
        assert 0 <= sra_teacher_horizon_shift < num_action_patches, \
            f"sra_teacher_horizon_shift must be in [0, num_action_patches), got " \
            f"{sra_teacher_horizon_shift} (num_action_patches={num_action_patches}, " \
            f"horizon={horizon}, action_patch_size={action_patch_size})"
        self.sra_teacher_horizon_shift = sra_teacher_horizon_shift
        self.num_action_patches = num_action_patches
        assert sra_teacher_chunk_shift_steps >= 0, \
            f"sra_teacher_chunk_shift_steps must be >= 0, got {sra_teacher_chunk_shift_steps}"
        self.sra_teacher_chunk_shift_steps = sra_teacher_chunk_shift_steps

        cprint(f"[ManiFlowTransformerImagePolicy] Initialized with parameters:", "yellow")
        cprint(f"  - horizon: {self.horizon}", "yellow")
        cprint(f"  - n_action_steps: {self.n_action_steps}", "yellow")
        cprint(f"  - n_obs_steps: {self.n_obs_steps}", "yellow")
        cprint(f"  - action_patch_size: {self.action_patch_size}", "yellow")
        cprint(f"  - num_inference_steps: {self.num_inference_steps}", "yellow")
        cprint(f"  - use_consistency: {self.use_consistency}", "yellow")
        cprint(f"  - flow_batch_ratio: {self.flow_batch_ratio}", "yellow")
        cprint(f"  - consistency_batch_ratio: {self.consistency_batch_ratio}", "yellow")
        cprint(f"  - denoise_timesteps: {self.denoise_timesteps}", "yellow")
        cprint(f"  - sample_t_mode_flow: {self.sample_t_mode_flow}", "yellow")
        cprint(f"  - sample_t_mode_consistency: {self.sample_t_mode_consistency}", "yellow")
        cprint(f"  - sample_dt_mode_consistency: {self.sample_dt_mode_consistency}", "yellow")
        cprint(f"  - sample_target_t_mode: {self.sample_target_t_mode}", "yellow")
        cprint(f"  - use_sra: {self.use_sra}", "yellow")
        if self.use_sra:
            cprint(f"  - sra_block_out_s: {self.sra_block_out_s}", "yellow")
            cprint(f"  - sra_block_out_t: {self.sra_block_out_t}", "yellow")
            cprint(f"  - sra_t_max: {self.sra_t_max}", "yellow")
            cprint(f"  - sra_loss_weight: {self.sra_loss_weight}", "yellow")
            cprint(f"  - sra_weight_schedule: {self.sra_weight_schedule}", "yellow")
            if self.sra_weight_schedule:
                cprint(f"  - sra_weight_base_scale: {self.sra_weight_base_scale}", "yellow")
                cprint(f"  - sra_weight_decay_start_frac: {self.sra_weight_decay_start_frac}", "yellow")
                cprint(f"  - sra_weight_decay_span_frac: {self.sra_weight_decay_span_frac}", "yellow")
            cprint(f"  - sra_mask_ratio: {self.sra_mask_ratio} ({self.sra_num_mask_groups} group(s))", "yellow")
            cprint(f"  - sra_teacher_t: {self.sra_teacher_t}", "yellow")
            cprint(f"  - sra_loss_type: {self.sra_loss_type}", "yellow")
            cprint(f"  - sra_teacher_horizon_shift: {self.sra_teacher_horizon_shift}", "yellow")
            cprint(f"  - sra_teacher_chunk_shift_steps: {self.sra_teacher_chunk_shift_steps}", "yellow")
            if self.sra_num_mask_groups > 1:
                cprint(f"  - sra_dual_time_scheduling: {self.sra_dual_time_scheduling}", "yellow")
                cprint(f"  - sra_attention_separation: {self.sra_attention_separation}", "yellow")
                cprint(f"  - sra_teacher_mask: {self.sra_teacher_mask}", "yellow")
                cprint(f"  - sra_full_sample_prob: {self.sra_full_sample_prob}", "yellow")

        print_params(self)

    def _sra_effective_weight(self, epoch=None, num_epochs=None):
        """
        Effective weight applied to the (unweighted) SRA loss this step.

        Mirrors SRA/DiT-SRA's train.py:
            align_loss_mean = align_loss.mean() * 0.4 * (0.1 ** (
                ((epoch - 149) / 1000 + 1) if epoch > 149 else 1))
        i.e. always down-weighted by an initial 10x factor (0.4 * 0.1),
        decaying by a further 10x every `span` epochs once `epoch` passes
        `start`. `start`/`span` are given here as fractions of num_epochs so
        the proportions match regardless of this run's total epoch count.

        Falls back to the flat `sra_loss_weight` (no decay) if scheduling is
        disabled via `sra_weight_schedule=False`, or if epoch/num_epochs
        aren't provided, e.g. when compute_loss is called from a context that
        doesn't track training progress.
        """
        if not self.sra_weight_schedule or num_epochs <= 0:
            return self.sra_loss_weight
        start = self.sra_weight_decay_start_frac * num_epochs
        span = self.sra_weight_decay_span_frac * num_epochs
        exponent = 1.0 if epoch <= start else (epoch - start) / span + 1.0
        if epoch <= start:
            return self.sra_loss_weight
        # the weight during the decay period
        exponent = (epoch - start) / span + 1.0
        return self.sra_loss_weight * self.sra_weight_base_scale * (0.1 ** exponent)

        if exponent==1.0:
            return self.sra_loss_weight * exponent
        else:    
            return self.sra_loss_weight * self.sra_weight_base_scale * (0.1 ** exponent)

    def _sra_align_loss(self, student_repr, teacher_repr):
        """Alignment loss between student/teacher representations, matching
        SRA/SiT-SRA_DTS_AS's ``Simpleloss`` (loss.py).

        Both representations are (B, T, D) with T the action-horizon axis.
        When `sra_teacher_horizon_shift` > 0, student position t is aligned
        with teacher position t + shift instead of the same position t (see
        constructor docstring), so both tensors are trimmed to the
        overlapping range before the loss is computed.
        """
        shift = self.sra_teacher_horizon_shift
        if shift:
            student_repr = student_repr[:, :-shift]
            teacher_repr = teacher_repr[:, shift:]
        if self.sra_loss_type == "sml1":
            return F.smooth_l1_loss(student_repr, teacher_repr, beta=0.05)
        elif self.sra_loss_type == "l2":
            return F.mse_loss(student_repr, teacher_repr)
        elif self.sra_loss_type == "l1":
            return F.l1_loss(student_repr, teacher_repr)
        elif self.sra_loss_type == "cos":
            return (1 - F.cosine_similarity(student_repr, teacher_repr, dim=-1)).mean()
        else:
            raise NotImplementedError(f"Unsupported sra_loss_type {self.sra_loss_type}")

    def _sample_sra_group_timesteps(self, batch_size, device):
        """
        Sample one timestep per mask group. Dual-time scheduling (DTS) samples
        each group independently; otherwise every group shares the first
        group's timestep (degenerates to a single shared timestep), mirroring
        SRA/SiT-SRA_DTS_AS's ``SRALoss._sample_group_timesteps``.
        """
        first_t = self.sample_t(batch_size, mode=self.sample_t_mode_flow).to(device).reshape(-1)
        if self.sra_num_mask_groups == 1 or not self.sra_dual_time_scheduling:
            return [first_t for _ in range(self.sra_num_mask_groups)]
        group_timesteps = [first_t]
        for _ in range(1, self.sra_num_mask_groups):
            group_timesteps.append(self.sample_t(batch_size, mode=self.sample_t_mode_flow).to(device).reshape(-1))
        return group_timesteps

    def _sra_target_t_for(self, t_group):
        """Per-group target_t for the (dt=0) flow branch, matching get_flow_velocity."""
        if self.sample_target_t_mode == "absolute":
            return t_group
        return torch.zeros_like(t_group)

    def _build_sra_dts_mix(self, x_0, x_1):
        """
        Build the SRA/DTS/AS mixed-noise-level training input: split the
        action horizon into `self.sra_num_mask_groups` token groups (each
        sample gets its own random group assignment), give each group its own
        timestep (dual-time scheduling), and mix the per-group interpolated
        trajectories/timesteps into a single (B,T,...) sequence per token
        group id. Mirrors SRA/SiT-SRA_DTS_AS's ``SRALoss.__call__`` masked branch.

        Group assignment is built at *patch* resolution (num_patches =
        horizon // action_patch_size) so every DiTX token belongs to exactly
        one noise-level group, matching how DiTX tokenizes the action
        horizon once action_patch_size > 1 (patch_size=1 makes num_patches
        == horizon, reproducing the original per-timestep grouping exactly).
        `x_t_mixed` is still mixed at the raw (unpatched) horizon resolution
        since it's the actual action tensor DiTX patchifies internally, so
        `group_ids` is expanded to that resolution (`group_ids_raw`, via
        repeat_interleave -- safe because every position within one patch
        shares its patch's group id by construction) for that mix only.
        `t_mixed`/`target_t_mixed` and the `group_ids` used for attention
        separation stay at patch resolution, matching the token count DiTX's
        forward() actually sees. See docs/action_patch.md.
        """
        batch_size, horizon = x_0.shape[0], x_0.shape[1]
        device = x_0.device
        num_patches = horizon // self.action_patch_size

        group_ids = build_group_mask(
            mask_ratio=self.sra_mask_ratio,
            batch_size=batch_size,
            seq_len=num_patches,
            device=device,
            full_sample_prob=self.sra_full_sample_prob,
        )  # (B, num_patches)
        group_ids_raw = group_ids.repeat_interleave(self.action_patch_size, dim=1)  # (B, T)

        group_timesteps = self._sample_sra_group_timesteps(batch_size, device)  # list of (B,)

        x_t_groups = [self.linear_interpolate(x_0, x_1, t.view(-1, 1, 1)) for t in group_timesteps]
        t_groups_tok = [t.view(-1, 1).expand(-1, num_patches) for t in group_timesteps]  # (B, num_patches) each
        target_t_groups_tok = [
            self._sra_target_t_for(t).view(-1, 1).expand(-1, num_patches) for t in group_timesteps
        ]

        x_t_mixed = mix_group_values(x_t_groups, group_ids_raw)
        t_mixed = mix_group_values(t_groups_tok, group_ids)
        target_t_mixed = mix_group_values(target_t_groups_tok, group_ids)

        return {
            "x_t_mixed": x_t_mixed,
            "t_mixed": t_mixed,
            "target_t_mixed": target_t_mixed,
            "group_ids": group_ids,
            "group_ids_raw": group_ids_raw,
            "group_timesteps": group_timesteps,
        }

    def _compute_sra_teacher_repr(self, mix_out, x_0, x_1, vis_cond, lang_cond, ema_model, horizon):
        """
        Teacher (EMA) forward pass for the alignment loss, generalizing the
        plain-SRA "sra"-offset teacher used when masking is disabled to also
        cover SRA/SiT-SRA_DTS_AS's "self_flow" and "same" teacher_t modes.

        Note on convention: SiT's forward flow runs clean(t=0) -> noise(t=1)
        and picks the *smallest* group timestep as the cleanest view for
        "self_flow"; ManiFlow's flow runs noise(t=0) -> clean(t=1), so the
        analogous "cleanest available view" is the *largest* group timestep.

        Same patch/raw resolution split as `_build_sra_dts_mix`: x-space
        mixes (`x_t_teacher`, built from (B,T,D) actions) use the raw-
        resolution `group_ids_raw`; `t_teacher`/`mask_teacher` (passed to
        `ema_model.model` as conditioning / the attention-separation
        `group_ids`) stay at patch resolution to match the token count
        DiTX's forward() sees for the teacher call too.
        """
        group_ids = mix_out["group_ids"]  # patch resolution (B, num_patches)
        group_ids_raw = mix_out["group_ids_raw"]  # raw resolution (B, T)
        group_timesteps = mix_out["group_timesteps"]
        num_groups = len(group_timesteps)
        num_patches = horizon // self.action_patch_size

        if self.sra_teacher_mask:
            mask_teacher = group_ids
            if self.sra_teacher_t == "self_flow":
                teacher_time_base = group_timesteps[0]
                for t_group in group_timesteps[1:]:
                    teacher_time_base = torch.maximum(teacher_time_base, t_group)
                teacher_branch = self.linear_interpolate(x_0, x_1, teacher_time_base.view(-1, 1, 1))
                teacher_groups = [teacher_branch] + [x_1 for _ in range(num_groups - 1)]
                x_t_teacher = mix_group_values(teacher_groups, group_ids_raw)
                t_teacher = teacher_time_base.view(-1, 1).expand(-1, num_patches)
            elif self.sra_teacher_t == "same":
                x_t_teacher = mix_out["x_t_mixed"]
                t_teacher = mix_out["t_mixed"]
            elif self.sra_teacher_t == "sra":
                teacher_groups_t = [
                    (t_group + self.sra_t_max * torch.rand_like(t_group)).clamp(max=1.0)
                    for t_group in group_timesteps
                ]
                x_t_teacher_groups = [
                    self.linear_interpolate(x_0, x_1, t.view(-1, 1, 1)) for t in teacher_groups_t
                ]
                x_t_teacher = mix_group_values(x_t_teacher_groups, group_ids_raw)
                t_teacher_groups_tok = [t.view(-1, 1).expand(-1, num_patches) for t in teacher_groups_t]
                t_teacher = mix_group_values(t_teacher_groups_tok, group_ids)
            else:
                raise NotImplementedError(f"Unsupported sra_teacher_t {self.sra_teacher_t}")
        else:
            mask_teacher = None
            if self.sra_teacher_t != "self_flow":
                raise NotImplementedError(
                    "sra_teacher_mask=False only supports sra_teacher_t='self_flow' when masking is "
                    "active (sra_num_mask_groups > 1), matching SRA/SiT-SRA_DTS_AS's loss.py"
                )
            teacher_time_base = group_timesteps[0]
            for t_group in group_timesteps[1:]:
                teacher_time_base = torch.maximum(teacher_time_base, t_group)
            x_t_teacher = self.linear_interpolate(x_0, x_1, teacher_time_base.view(-1, 1, 1))
            t_teacher = teacher_time_base.view(-1, 1).expand(-1, num_patches)

        target_t_teacher = torch.zeros_like(t_teacher)

        with torch.no_grad():
            # apply_sra_head intentionally omitted (defaults to False): the
            # teacher representation stays un-projected, matching SRA/DiT-SRA
            # where only the student passes through the predictor head.
            _, teacher_repr = ema_model.model(
                sample=x_t_teacher,
                timestep=t_teacher,
                target_t=target_t_teacher,
                vis_cond=vis_cond,
                lang_cond=lang_cond,
                group_ids=mask_teacher if self.sra_attention_separation else None,
                return_block_output=self.sra_block_out_t,
            )
        return teacher_repr

    def _prepare_sra_teacher_chunk(self, batch, flow_batchsize):
        """
        Inter-chunk SRA teacher input: the clean action target (x_1) and
        vis_cond for the teacher's own, temporally shifted obs/action window
        ("obs_shifted"/"action_shifted" in `batch`, decoded by
        LiberoImageDataset when its sra_teacher_chunk_shift_steps matches
        self.sra_teacher_chunk_shift_steps — see that class's docstring).

        Only covers the flow-batch slice (SRA/consistency never touch the
        rest of the batch), so the obs_encoder only runs on what's needed
        here rather than the full batch like the student's vis_cond does.
        Callers substitute this in place of the student's own (x_1, vis_cond)
        wherever the teacher branch builds its x_t (see compute_loss) — the
        teacher's own teacher_t sampling (self_flow/same/sra) and, if set,
        sra_teacher_horizon_shift's intra-window position shift then apply on
        top of this already time-shifted window unchanged.
        """
        assert 'obs_shifted' in batch and 'action_shifted' in batch, (
            "sra_teacher_chunk_shift_steps > 0 requires the dataset to provide "
            "'obs_shifted'/'action_shifted' — set task.dataset.sra_teacher_chunk_shift_steps "
            "to the same value (see LiberoImageDataset)"
        )
        nobs_shifted = self.normalizer.normalize(batch['obs_shifted'])
        nactions_shifted = self.normalizer['action'].normalize(
            batch['action_shifted']).to(self.device)[:flow_batchsize]
        this_nobs_shifted = dict_apply(
            nobs_shifted, lambda x: x[:flow_batchsize, :self.n_obs_steps, ...].to(self.device))
        nobs_features_shifted = self.obs_encoder(this_nobs_shifted)
        vis_cond_shifted = nobs_features_shifted.reshape(flow_batchsize, -1, self.obs_feature_dim)
        return nactions_shifted, vis_cond_shifted

    # ========= inference  ============
    def conditional_sample(self, 
            condition_data, 
            vis_cond=None,
            lang_cond=None,
            **kwargs
            ):
        
        noise = torch.randn(
            size=condition_data.shape, 
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=None)
        
        ode_traj = self.sample_ode(
            x0 = noise, 
            N = self.num_inference_steps,
            vis_cond=vis_cond,
            lang_cond=lang_cond,
           **kwargs)
        
        return ode_traj[-1] # sample ode returns the whole traj, return the last one
    


    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        result: must include "action" key
        """
        # normalize input
        nobs = self.normalizer.normalize(obs_dict)
        
        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        T = self.horizon
        Da = self.action_dim
        Do = self.obs_feature_dim
        To = self.n_obs_steps

        # build input
        device = self.device
        dtype = self.dtype

        # handle different ways of passing observation
        vis_cond = None
        lang_cond = None

        if self.language_conditioned:
            # assume nobs has 'task_name' key for language condition
            lang_cond = nobs.get('task_name', None)
            assert lang_cond is not None, "Language goal is required"

        # condition through visual feature
        this_nobs = dict_apply(nobs, lambda x: x[:,:To,...].to(device))
        nobs_features = self.obs_encoder(this_nobs).to(device) 
        vis_cond = nobs_features.reshape(B, -1, Do) # B, self.n_obs_steps*L, Do
        # empty data for action
        cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)

        # run sampling
        nsample = self.conditional_sample(
            cond_data, 
            vis_cond=vis_cond,
            lang_cond=lang_cond,
            **self.kwargs)
        
        # unnormalize prediction
        naction_pred = nsample[...,:Da]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)

        # get action
        start = To - 1
        end = start + self.n_action_steps
        action = action_pred[:,start:end]
        
        # get prediction
        result = {
            'action': action,
            'action_pred': action_pred,
        }
        
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def get_optimizer(
            self, 
            lr: float,
            weight_decay: float,
            obs_encoder_lr: float = None,
            obs_encoder_weight_decay: float = None,
            betas: Tuple[float, float] = (0.9, 0.95)
        ) -> torch.optim.Optimizer:
        optim_groups = self.model.get_optim_groups(
            weight_decay=weight_decay)
        
        backbone_params = list()
        other_obs_params = list()
        if obs_encoder_lr is not None:
            cprint(f"[ManiFlowTransformerImagePolicy] Use different lr for obs_encoder: {obs_encoder_lr}", "yellow")
            for key, value in self.obs_encoder.named_parameters():
                if key.startswith('key_model_map'):
                    backbone_params.append(value)
                else:
                    other_obs_params.append(value)
            optim_groups.append({
                "params": backbone_params,
                "weight_decay": obs_encoder_weight_decay,
                "lr": obs_encoder_lr # for fine tuning
            })
            optim_groups.append({
                "params": other_obs_params,
                "weight_decay": obs_encoder_weight_decay
            })
        optimizer = torch.optim.AdamW(
            optim_groups, lr=lr, betas=betas
        )
        return optimizer
    
    def sample_t(self, batch_size, mode="uniform"):
        """
        Sample t for flow matching or consistency training.
        """
        if mode == "uniform":
            t = torch.rand((batch_size,), device=self.device)
        elif mode == "lognorm":
            t = sample_logit_normal(batch_size, m=self.lognorm_m, s=self.lognorm_s, device=self.device)
        elif mode == "mode":
            t = sample_mode(batch_size, s=self.mode_s, device=self.device)
        elif mode == "cosmap":
            t = sample_cosmap(batch_size, device=self.device)
        elif mode == "beta":
            t = sample_beta(batch_size, device=self.device)
        elif mode == "discrete":
            t = torch.randint(low=0, high=self.denoise_timesteps, size=(batch_size,)).float()
            t = t / self.denoise_timesteps
        else:
            raise ValueError(f" Unsupported sample_t_mode {mode}. Choose from 'uniform', 'lognorm', 'mode', 'cosmap', 'beta', 'discrete'.")
        return t

    def sample_dt(self, batch_size, sample_dt_mode="uniform"):
        """
        Sample dt for consistency training.
        """
        if sample_dt_mode == "uniform":
            dt = torch.rand((batch_size,), device=self.device)
        else:
            raise ValueError(f"Unsupported sample_dt_mode {sample_dt_mode}")
        
        return dt
    
    def linear_interpolate(self, noise, target, timestep, epsilon=0.0):
        """
        Linear interpolation between noise and target data with optional noise preservation.
        
        Args:
            noise (Tensor): Initial noise at t=0
            target (Tensor): Target data point at t=1  
            timestep (float): Interpolation parameter in [0, 1]
                            t=0 returns pure noise, t=1 returns target + epsilon*noise
            epsilon (float): Noise preservation factor. Controls minimum noise retained.
                            Default 0.0 for standard linear interpolation.
                            
        Returns:
            Tensor: Interpolated data point at given timestep
            
        Examples:
            >>> # Standard linear interpolation (epsilon=0)
            >>> result = linear_interpolate(noise, data, 0.5)  # 50% noise + 50% data
            
            >>> # With noise preservation (epsilon=0.01) 
            >>> result = linear_interpolate(noise, data, 1.0, epsilon=0.01)  # data + 1% noise
        """
        # Calculate noise coefficient with epsilon adjustment
        noise_coeff = 1.0 - (1.0 - epsilon) * timestep
        
        # Linear combination: preserved_noise + scaled_target
        interpolated_data_point = noise_coeff * noise + timestep * target
        
        return interpolated_data_point

    
    def get_flow_velocity(self, actions, **model_kwargs):
        """
        Get flow velocity targets for training.
        Flow training is used to train the model to predict instantaneous velocity given a timestep.
        """
        target_dict = {}
        
        # get visual and language conditions
        vis_cond = model_kwargs.get('vis_cond', None)
        lang_cond = model_kwargs.get('lang_cond', None)
        flow_batchsize = actions.shape[0]
        device = actions.device
        
        # sample t and dt for flow
        # dt is zero for flow, as we aim to predict the instantaneous velocity at t.
        # (Only the consistency branch teaches the model non-zero target_t/jump-size
        # values; when use_consistency=False, target_t is held at 0 during both
        # training and inference, i.e. it carries no information, matching plain
        # flow matching where v_theta only depends on (x_t, t).)
        t_flow = self.sample_t(flow_batchsize, mode=self.sample_t_mode_flow).to(device)
        t_flow = t_flow.view(-1, 1, 1)
        dt_flow = torch.zeros((flow_batchsize,), device=device)

        # get target timestep
        # target_t_flow is the target timestep for the flow step
        # it can be either absolute or relative to t_flow
        # if absolute, it is t_flow + dt_flow
        # if relative, it is just dt_flow
        if self.sample_target_t_mode == "absolute":
            target_t_flow = t_flow.squeeze() + dt_flow
        elif self.sample_target_t_mode == "relative":
            target_t_flow = dt_flow
        
        # compute interpolated data points at t and predict flow velocity
        x_0_flow = torch.randn_like(actions, device=device) 
        x_1_flow = actions.to(device) 
        x_t_flow = self.linear_interpolate(x_0_flow, x_1_flow, t_flow, epsilon=0.0)
        v_t_flow = x_1_flow - x_0_flow

        target_dict['x_t'] = x_t_flow
        target_dict['t'] = t_flow
        target_dict['target_t'] = target_t_flow
        target_dict['v_target'] = v_t_flow
        target_dict['x_0'] = x_0_flow
        target_dict['x_1'] = x_1_flow
        target_dict['vis_cond'] = vis_cond
        target_dict['lang_cond'] = lang_cond

        return target_dict
    
    def get_consistency_velocity(self, actions, **model_kwargs):
        """
        Get consistency velocity targets for training.
        Consistency training is used to train the model to be consistent across different timesteps.
        """
        target_dict = {}
        
        # get visual and language conditions
        vis_cond = model_kwargs.get('vis_cond', None)
        lang_cond = model_kwargs.get('lang_cond', None)
        ema_model = model_kwargs.get('ema_model', None)
        consistency_batchsize = actions.shape[0]
        device = actions.device

        # sample t and dt for consistency training
        t_ct = self.sample_t(consistency_batchsize, mode=self.sample_t_mode_consistency).to(device)
        t_ct = t_ct.view(-1, 1, 1)
        delta_t1 = self.sample_dt(consistency_batchsize, sample_dt_mode=self.sample_dt_mode_consistency).to(device)
        # delta_t2 = self.sample_dt(consistency_batchsize, sample_dt_mode=self.sample_dt_mode_consistency).to(device)
        delta_t2 = delta_t1.clone() # use the same delta_t or resample a new one

        # compute next timestep
        t_next = t_ct.squeeze() + delta_t1
        t_next = torch.clamp(t_next, max=1.0) # clip t to ensure it does not exceed 1.0
        t_next = t_next.view(-1, 1, 1)
        
        # compute target timestep
        # target_t_next is the target timestep for the next step
        # it can be either absolute or relative to t_next
        # if absolute, it is t_next + delta_t2
        # if relative, it is just delta_t2
        if self.sample_target_t_mode == "absolute":
            target_t_next = t_next.squeeze() + delta_t2
        elif self.sample_target_t_mode == "relative":
            target_t_next = delta_t2

        # compute interpolated data points at timestep t and t_next
        x0_ct = torch.randn_like(actions, device=device) 
        x1_ct = actions.to(device) 
        x_t_ct = self.linear_interpolate(x0_ct, x1_ct, t_ct, epsilon=0.0)
        x_t_next = self.linear_interpolate(x0_ct, x1_ct, t_next, epsilon=0.0)

        # predict the average velocity from t_next toward next target (t_next + delta_t2)
        with torch.no_grad():
            v_avg_to_next_target = ema_model.model(
                sample=x_t_next, 
                timestep=t_next.squeeze(),
                target_t=target_t_next.squeeze(), 
                vis_cond=vis_cond[-consistency_batchsize:],
                lang_cond=lang_cond[-consistency_batchsize:] if lang_cond is not None else None,
            ) 
        # predict the target data point using the average velocity
        pred_x1_ct = x_t_next + (1 - t_next) * v_avg_to_next_target
        # estimate the velocity at t by using the predicted endpoint
        v_ct = (pred_x1_ct - x_t_ct) / (1 - t_ct)

        # target_t_ct is the target timestep for the current timestep t
        target_t_ct = delta_t1 if self.sample_target_t_mode == "relative" else t_next.squeeze()
        
        target_dict['x_t'] = x_t_ct
        target_dict['t'] = t_ct
        target_dict['target_t'] = target_t_ct
        target_dict['v_target'] = v_ct

        return target_dict
    
    @torch.no_grad()
    def sample_ode(self, x0=None, N=None, **model_kwargs):
        ### NOTE: Use Euler method to sample from the learned flow
        if N is None:
            N = self.num_inference_steps
        dt = 1./N
        traj = [] # to store the trajectory
        x = x0.detach().clone()
        batchsize = x.shape[0]

        t = torch.arange(0, N, device=x0.device, dtype=x0.dtype) / N
        traj.append(x.detach().clone())

        for i in range(N):
            ti = torch.ones((batchsize,), device=self.device) * t[i]
            if not self.use_consistency:
                # Plain flow matching: dt_flow was held at 0 throughout training
                # (see get_flow_velocity), so query the model the same way here -
                # target_t carries no jump-size information without consistency
                # training. Gradual denoising instead comes purely from taking N
                # small Euler steps of size dt along the instantaneous flow.
                target_t = ti if self.sample_target_t_mode == "absolute" else torch.zeros((batchsize,), device=self.device)
            elif self.sample_target_t_mode == "absolute":
                target_t = ti + dt
            elif self.sample_target_t_mode == "relative":
                target_t = dt
            pred = self.model(x, ti, target_t=target_t, **model_kwargs)
            x = x.detach().clone() + pred * dt
            traj.append(x.detach().clone())

        return traj

    def compute_loss(self, batch, ema_model=None, epoch=None, num_epochs=None, **kwargs):
        # normalize input
        nobs = self.normalizer.normalize(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action']).to(self.device)

        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]

        # handle different ways of passing observation
        local_cond = None
        vis_cond = None
        trajectory = nactions
        cond_data = trajectory
        lang_cond = None
        ema_model = ema_model

        if self.language_conditioned:
            # we assume language condition is passed as 'task_name'
            lang_cond = nobs.get('task_name', None)
            assert lang_cond is not None, "Language goal is required"

        # reshape B, T, ... to B*T
        this_nobs = dict_apply(nobs, 
            lambda x: x[:,:self.n_obs_steps,...].to(self.device))
        nobs_features = self.obs_encoder(this_nobs)
        vis_cond = nobs_features.reshape(batch_size, -1, self.obs_feature_dim)
        
        """Get flow and consistency targets"""
        if self.use_consistency:
            flow_batchsize = int(batch_size * self.flow_batch_ratio)
            consistency_batchsize = int(batch_size * self.consistency_batch_ratio)
        else:
            flow_batchsize = batch_size
            consistency_batchsize = 0

        # Get flow targets
        flow_target_dict = self.get_flow_velocity(nactions[:flow_batchsize],
                                                    vis_cond=vis_cond[:flow_batchsize],
                                                    lang_cond=lang_cond[:flow_batchsize] if lang_cond is not None else None)

        # SRA/DTS/AS: when masking is active (sra_num_mask_groups > 1), the
        # *main* denoising forward pass itself is replaced by the group-mixed,
        # multiple-noise-level sequence - masking isn't just an auxiliary
        # branch, matching SRA/SiT-SRA_DTS_AS's loss.py where `model_output_gen`
        # (the primary flow-matching prediction) comes from the mixed input
        # whenever a mask is built. With the default sra_mask_ratio=1.0 (a
        # single group), sra_active_mask is always False and this reduces
        # exactly to the plain-SRA forward pass below.
        sra_active_mask = self.use_sra and self.sra_num_mask_groups > 1
        sra_lang_cond = flow_target_dict['lang_cond'][:flow_batchsize] if lang_cond is not None else None

        # Inter-chunk SRA teacher (see _prepare_sra_teacher_chunk): the
        # teacher's clean-target/vis_cond default to the student's own window
        # (x_1_teacher/vis_cond_teacher below are then just aliases with no
        # extra compute) unless sra_teacher_chunk_shift_steps opts into a
        # temporally shifted window instead. lang_cond is reused as-is either
        # way — the task instruction doesn't change within one episode.
        if self.use_sra and self.sra_teacher_chunk_shift_steps > 0:
            x_1_teacher, vis_cond_teacher = self._prepare_sra_teacher_chunk(batch, flow_batchsize)
        else:
            x_1_teacher = flow_target_dict['x_1']
            vis_cond_teacher = vis_cond[:flow_batchsize]

        if sra_active_mask:
            sra_mix = self._build_sra_dts_mix(flow_target_dict['x_0'], flow_target_dict['x_1'])
            v_flow_pred, student_repr = self.model(
                sample=sra_mix['x_t_mixed'],
                timestep=sra_mix['t_mixed'],
                target_t=sra_mix['target_t_mixed'],
                vis_cond=vis_cond[:flow_batchsize],
                lang_cond=sra_lang_cond,
                group_ids=sra_mix['group_ids'] if self.sra_attention_separation else None,
                return_block_output=self.sra_block_out_s,
                apply_sra_head=True,
            )
        elif self.use_sra:
            # Student forward pass — also returns intermediate block output when SRA is enabled
            v_flow_pred, student_repr = self.model(
                sample=flow_target_dict['x_t'],
                timestep=flow_target_dict['t'].squeeze(),
                target_t=flow_target_dict['target_t'].squeeze(),
                vis_cond=vis_cond[:flow_batchsize],
                lang_cond=sra_lang_cond,
                return_block_output=self.sra_block_out_s,
                apply_sra_head=True,
            )
        else:
            v_flow_pred = self.model(
                sample=flow_target_dict['x_t'],
                timestep=flow_target_dict['t'].squeeze(),
                target_t=flow_target_dict['target_t'].squeeze(),
                vis_cond=vis_cond[:flow_batchsize],
                lang_cond=sra_lang_cond,
            )
        v_flow_pred_magnitude = torch.sqrt(torch.mean(v_flow_pred ** 2)).item()

        """Compute losses"""
        loss = 0.

        # compute flow loss. v_target = x_1 - x_0 is constant along the linear
        # path regardless of timestep, so it needs no group-mixing even when
        # sra_active_mask uses a per-token mix of x_t/t/target_t above.
        v_flow_target = flow_target_dict['v_target']
        loss_flow = F.mse_loss(v_flow_pred, v_flow_target, reduction='none')
        loss_flow = reduce(loss_flow, 'b ... -> b (...)', 'mean')
        loss += loss_flow.mean()
        loss_flow = loss_flow.mean().item()

        # SRA loss: align student's early-block repr (high noise) with
        # teacher EMA's later-block repr (low noise, larger t in maniflow)
        if self.use_sra:
            assert ema_model is not None, "ema_model is required for SRA training"
            if sra_active_mask:
                teacher_repr = self._compute_sra_teacher_repr(
                    sra_mix, flow_target_dict['x_0'], x_1_teacher,
                    vis_cond_teacher, sra_lang_cond, ema_model, horizon,
                )
            else:
                # plain SRA (no masking): teacher sees a single cleaner-by-delta
                # view of the same trajectory ("sra" teacher_t offset), or the
                # exact same (t, x_t) as the student ("self_flow" - trivial
                # without masking, since there's only one timestep to reuse).
                t_student = flow_target_dict['t'].squeeze()  # (B,)
                if self.sra_teacher_t == "sra":
                    delta_t_sra = self.sra_t_max * torch.rand_like(t_student)
                    t_teacher = (t_student + delta_t_sra).clamp(max=1.0)
                elif self.sra_teacher_t == "self_flow":
                    t_teacher = t_student
                else:
                    raise NotImplementedError(
                        f"sra_teacher_t={self.sra_teacher_t} requires masking "
                        "(sra_mask_ratio with >1 group) to be meaningful, matching "
                        "SRA/SiT-SRA_DTS_AS's loss.py"
                    )
                x_t_teacher = self.linear_interpolate(
                    flow_target_dict['x_0'],
                    x_1_teacher,
                    t_teacher.view(-1, 1, 1),
                )
                target_t_teacher = torch.zeros_like(t_teacher)  # instantaneous velocity
                with torch.no_grad():
                    # apply_sra_head intentionally omitted (defaults to False): the
                    # teacher representation stays un-projected, matching SRA/DiT-SRA
                    # where only the student passes through the predictor head.
                    _, teacher_repr = ema_model.model(
                        sample=x_t_teacher,
                        timestep=t_teacher,
                        target_t=target_t_teacher,
                        vis_cond=vis_cond_teacher,
                        lang_cond=sra_lang_cond,
                        return_block_output=self.sra_block_out_t,
                    )
            loss_sra = self._sra_align_loss(student_repr, teacher_repr)
            sra_weight = self._sra_effective_weight(epoch=epoch, num_epochs=num_epochs)
            loss += loss_sra * sra_weight
            loss_sra = loss_sra.item()
        else:
            loss_sra = 0.0
            sra_weight = 0.0

        if self.use_consistency:
            # Get consistency targets
            consistency_target_dict = self.get_consistency_velocity(
                nactions[flow_batchsize:flow_batchsize + consistency_batchsize],
                vis_cond=vis_cond[flow_batchsize:flow_batchsize + consistency_batchsize],
                lang_cond=lang_cond[flow_batchsize:flow_batchsize + consistency_batchsize] if lang_cond is not None else None,
                ema_model=ema_model,
            )
            v_ct_pred = self.model(
                sample=consistency_target_dict['x_t'],
                timestep=consistency_target_dict['t'].squeeze(),
                target_t=consistency_target_dict['target_t'].squeeze(),
                vis_cond=vis_cond[flow_batchsize:flow_batchsize + consistency_batchsize],
                lang_cond=lang_cond[flow_batchsize:flow_batchsize + consistency_batchsize] if lang_cond is not None else None,
            )
            v_ct_pred_magnitude = torch.sqrt(torch.mean(v_ct_pred ** 2)).item()

            # compute consistency training loss
            v_ct_target = consistency_target_dict['v_target']
            loss_ct = F.mse_loss(v_ct_pred, v_ct_target, reduction='none')
            loss_ct = reduce(loss_ct, 'b ... -> b (...)', 'mean')
            loss += loss_ct.mean()
            loss_ct = loss_ct.mean().item()
        else:
            loss_ct = 0.0
            v_ct_pred_magnitude = 0.0

        loss = loss.mean()
        loss_dict = {
                'loss_flow': loss_flow,
                'loss_ct': loss_ct,
                'loss_sra': loss_sra,
                'sra_weight': sra_weight,
                'v_flow_pred_magnitude': v_flow_pred_magnitude,
                'v_ct_pred_magnitude': v_ct_pred_magnitude,
                'bc_loss': loss.item(),
        }

        return loss, loss_dict
