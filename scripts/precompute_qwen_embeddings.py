#!/usr/bin/env python
"""
Precompute QwenObsEncoder's joint image+text embedding for every frame of a
LIBERO LeRobot-format dataset, so training can skip the Qwen forward pass.

The backbone is frozen (see maniflow/model/vision_2d/qwen_obs_encoder.py), so
each frame's embedding never changes during training: running Qwen once per
frame here replaces running it n_obs_steps times per sample per epoch. Writes
one (T, hidden_size) float32 array per episode to

    <task dataset dir>/qwen_embed/episode_XXXXXX.npy

which LiberoImageDataset(use_qwen_embed_cache=True) loads as obs["qwen_embed"].

Frames go through the dataset's own video decoding and [-1, 1] normalization
and then QwenObsEncoder.encode_batch(), i.e. the same code as the encoder's
live path (used at rollout time). Batch composition still changes the result
slightly, because the backbone runs in bfloat16.

The cache depends on the model, the set of camera views and the prompt format:
pass --overwrite after changing any of them.

Needs transformers >= 5.2 (Qwen3_5Model).

Usage
-----
    python scripts/precompute_qwen_embeddings.py \\
        --dataset_dirs data/libero/datasets/lerobot/libero_spatial \\
                       data/libero/datasets/lerobot/libero_object

    # 4 GPUs: one process per shard (episodes are split round-robin)
    for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$i python scripts/precompute_qwen_embeddings.py \\
            --dataset_dirs data/libero/datasets/lerobot/libero_* \\
            --num_shards 4 --shard_index $i &
    done; wait

Then train with:
    +task.dataset.use_qwen_embed_cache=true
"""

import argparse
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "ManiFlow"))

from maniflow.dataset.libero_dataset import (  # noqa: E402
    LiberoImageDataset,
    _decode_video_frames,
    _discover_lerobot_dirs,
)
from maniflow.model.common.normalizer import get_image_range_normalizer  # noqa: E402
from maniflow.model.vision_2d.qwen_obs_encoder import QwenObsEncoder  # noqa: E402


def build_encoder(model_name: str, image_size: int, use_wrist_image: bool, device: str) -> QwenObsEncoder:
    rgb = {"shape": [3, image_size, image_size], "type": "rgb", "horizon": 1}
    obs_meta = {"image": rgb}
    if use_wrist_image:
        obs_meta["wrist_image"] = rgb
    return QwenObsEncoder(shape_meta={"obs": obs_meta}, model_name=model_name).to(device)


@torch.no_grad()
def embed_episode(encoder: QwenObsEncoder, episode, image_size: int, batch_size: int) -> np.ndarray:
    normalizer = get_image_range_normalizer()
    chunks = []
    for start in range(0, episode.length, batch_size):
        frame_indices = list(range(start, min(start + batch_size, episode.length)))
        views = [
            normalizer.normalize(torch.from_numpy(
                _decode_video_frames(episode.video_paths[key], frame_indices, image_size)
            ))
            for key in encoder.rgb_keys
        ]
        images_per_sample = [
            [encoder._to_pil(view[i]) for view in views] for i in range(len(frame_indices))
        ]
        instructions = [episode.language_instruction] * len(frame_indices)
        chunks.append(encoder.encode_batch(images_per_sample, instructions).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dirs", nargs="+", required=True,
                        help="LeRobot dataset roots, as in task.dataset_base_path (one per suite).")
    parser.add_argument("--model_name", default="Qwen/Qwen3.5-0.8B",
                        help="Must match policy.obs_encoder.model_name.")
    parser.add_argument("--image_size", type=int, default=256, help="Must match task.dataset.image_size.")
    parser.add_argument("--no_wrist_image", action="store_true",
                        help="Set when training with task.use_wrist_image=false.")
    parser.add_argument("--batch_size", type=int, default=64, help="Frames per Qwen forward pass.")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true", help="Recompute episodes that already have a cache file.")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    jobs = []  # (episode, output path)
    for root in args.dataset_dirs:
        for ds_dir in _discover_lerobot_dirs(pathlib.Path(root)):
            for episode in LiberoImageDataset._load_dir(ds_dir):
                stem = pathlib.Path(episode.video_paths["image"]).stem  # episode_XXXXXX
                jobs.append((episode, ds_dir / "qwen_embed" / f"{stem}.npy"))
    n_total = len(jobs)
    jobs = jobs[args.shard_index :: args.num_shards]
    if not args.overwrite:
        jobs = [job for job in jobs if not job[1].exists()]
    print(f"{n_total} episodes, {len(jobs)} to compute in shard {args.shard_index}/{args.num_shards}", flush=True)

    encoder = build_encoder(args.model_name, args.image_size, not args.no_wrist_image, args.device)

    n_frames = 0
    t_start = time.time()
    for i, (episode, out_path) in enumerate(jobs, 1):
        embeds = embed_episode(encoder, episode, args.image_size, args.batch_size)
        assert embeds.shape == (episode.length, encoder.hidden_size)
        out_path.parent.mkdir(exist_ok=True)
        # Written under another name first, so an interrupted run never leaves
        # a truncated file that the next run would skip as already done.
        tmp_path = out_path.with_suffix(".tmp")
        with open(tmp_path, "wb") as f:
            np.save(f, embeds)
        tmp_path.rename(out_path)

        n_frames += episode.length
        if i % 20 == 0 or i == len(jobs):
            elapsed = time.time() - t_start
            print(f"  {i}/{len(jobs)} episodes, {n_frames / elapsed:.1f} frames/s ({elapsed:.0f}s elapsed)", flush=True)


if __name__ == "__main__":
    main()
