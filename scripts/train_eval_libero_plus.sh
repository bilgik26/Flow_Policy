#!/usr/bin/env bash
# Train and evaluate Flow_Policy with the "libero_plus_robustness" method
# (task=libero_all4_plus): train on ALL LIBERO data (libero_spatial +
# libero_object + libero_goal + libero_10, no held-out task, no val_loss) and
# measure robustness at every rollout on LIBERO-plus perturbation variants.
# For the "seen_unseen" method (held-out LIBERO tasks, vanilla LIBERO), use
# scripts/train_eval_libero.sh instead -- that script is unchanged.
#
# Usage:
#   bash scripts/train_eval_libero_plus.sh [gpu_id(s)] [seed] [exp_name] [mode] [extra hydra overrides...]
#
# Arguments:
#   gpu_id(s)   : GPU index, or a comma-separated list for multi-GPU DDP
#                 training (default: 0). e.g. "0,1,2,3" trains with 4 GPUs
#                 and multiplies the global batch size by 4 (dataloader.batch_size
#                 is per-GPU). "eval" mode always runs single-GPU (uses the
#                 first listed GPU).
#   seed        : random seed (default: 42)
#   exp_name    : wandb/run name (default: libero_all4_plus)
#   mode        : "train" (default) or "eval"
#
# Examples:
#   bash scripts/train_eval_libero_plus.sh 0,1,2,3 42 libero_all4_plus_run train  # 4-GPU DDP
#   bash scripts/train_eval_libero_plus.sh 0 42 myrun train \
#       task.env_runner.episodes_per_category=20
#
# Rollout metrics (maniflow/config/task/libero_all4_plus.yaml,
# maniflow/common/libero_plus_split.py): for each of LIBERO-plus's 7
# perturbation categories, episodes_per_category (default 10) variants are
# sampled from the 4 suites with a fixed seed (category_split_seed,
# independent of the seed above, so the same variants are evaluated at every
# rollout of every run), reported as mean_<category>_success_rates.
#
# There is no val_loss here, so top-K checkpoints are selected by
# mean_success_rates (overall rollout success rate) instead -- see TOPK_ARGS
# below. It is only available on epochs that run a rollout, and a top-K save
# on any other epoch is skipped with just a "Checkpoint error" message: keep
# training.checkpoint_every a multiple of training.rollout_every.
#
# To evaluate an existing checkpoint, scripts/eval_checkpoint_libero_plus.sh
# is easier to use than "eval" mode here.

set -euo pipefail
set -a
source .env
set +a

GPU="${1:-0}"
SEED="${2:-42}"
EXP_NAME="${3:-libero_all4_plus}"
MODE="${4:-train}"        # "train" or "eval"
EXTRA_ARGS=("${@:5}")     # additional hydra overrides
TASK_SUITE="libero_all4_plus"

# GPU may be "0" or a comma-separated list like "0,1,2,3" for multi-GPU DDP.
IFS=',' read -ra GPU_LIST <<< "$GPU"
NUM_GPUS="${#GPU_LIST[@]}"
if [[ "$MODE" == "eval" && "$NUM_GPUS" -gt 1 ]]; then
    echo "NOTE: eval mode does not use DDP; using only the first GPU (${GPU_LIST[0]}) of: $GPU"
    GPU="${GPU_LIST[0]}"
    NUM_GPUS=1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(dirname "$SCRIPT_DIR")"

# LIBERO-plus replaces vanilla LIBERO's `libero` package, so it needs its own
# venv and its own LIBERO config dir -- see docs/setup_and_train_libero_plus.md.
VENV="$WORKSPACE/.venv-libero-plus"
export LIBERO_CONFIG_PATH="$HOME/.libero-plus"

# LIBERO-plus imports wand (ImageMagick) unconditionally, so libMagickWand
# must be loadable to import LiberoEnv at all. Provided by a user-space
# micromamba env (docs/setup_and_train_libero_plus.md).
MAGICK_ENV="/storage/home/bilgehan.sakai/.local/share/mamba/envs/libmagickwand"
export MAGICK_HOME="$MAGICK_ENV"
export LD_LIBRARY_PATH="$MAGICK_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# If not inside Singularity, re-invoke via the container (osmesa requires it)
if [[ -z "${SINGULARITY_CONTAINER:-}" ]]; then
    SIF="/home/bilgehan.sakai/singularity/sif/flow_policy_robocasa.sif"
    if [[ ! -f "$SIF" ]]; then
        echo "ERROR: Singularity image not found at $SIF"
        exit 1
    fi
    echo "=== Re-invoking inside Singularity container ==="
    exec singularity exec --nv \
        --bind "/home/bilgehan.sakai:/home/bilgehan.sakai" \
        --bind "/storage/home/bilgehan.sakai:/storage/home/bilgehan.sakai" \
        --env MUJOCO_GL=osmesa \
        --env PYOPENGL_PLATFORM=osmesa \
        --env CUDA_VISIBLE_DEVICES="$GPU" \
        --env LIBERO_CONFIG_PATH="$LIBERO_CONFIG_PATH" \
        --env MAGICK_HOME="$MAGICK_HOME" \
        --env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
        ${WANDB_API_KEY:+--env WANDB_API_KEY="$WANDB_API_KEY"} \
        "$SIF" \
        bash "$SCRIPT_DIR/train_eval_libero_plus.sh" "$@"
fi

if [[ ! -d "$VENV" ]]; then
    echo "ERROR: venv not found at $VENV. See docs/setup_and_train_libero_plus.md."
    exit 1
fi
source "$VENV/bin/activate"

# MuJoCo headless rendering (both vars required; container sets PYOPENGL_PLATFORM=egl by default)
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="$GPU"

cd "$WORKSPACE/ManiFlow"

# monitor_key, mode and the metric in format_str must agree: "best" checkpoint
# selection parses "<monitor_key>=<value>" out of the file name.
TOPK_ARGS=(
    checkpoint.topk.monitor_key=mean_success_rates
    checkpoint.topk.mode=max
    "checkpoint.topk.format_str='epoch={epoch:04d}-mean_success_rates={mean_success_rates:.4f}.ckpt'"
)

RUN_DIR="${RUN_DIR:-$WORKSPACE/ManiFlow/data/outputs/$(date +%Y.%m.%d)/$(date +%H.%M.%S)_${EXP_NAME}_seed${SEED}}"

if [[ "$MODE" == "eval" ]]; then
    echo "=== Evaluation only mode (task_suite=${TASK_SUITE}) ==="
    python -m maniflow.workspace.eval_maniflow_libero_workspace \
        --config-name maniflow_image_timm_policy_libero \
        task="$TASK_SUITE" \
        training.seed="$SEED" \
        training.device="cuda:0" \
        exp_name="$EXP_NAME" \
        "hydra.run.dir=$RUN_DIR" \
        "${TOPK_ARGS[@]}" \
        "${EXTRA_ARGS[@]}"
else
    echo "=== Training mode (task_suite=${TASK_SUITE}, ${NUM_GPUS} GPU(s): ${GPU}) ==="
    # training.device is only used for the num_gpus=1 path; with num_gpus>1 the
    # workspace picks cuda:<local_rank> per spawned process instead.
    python -m maniflow.workspace.train_maniflow_libero_workspace \
        --config-name maniflow_image_timm_policy_libero \
        task="$TASK_SUITE" \
        training.seed="$SEED" \
        training.device="cuda:0" \
        training.num_gpus="$NUM_GPUS" \
        exp_name="$EXP_NAME" \
        "hydra.run.dir=$RUN_DIR" \
        "${TOPK_ARGS[@]}" \
        "${EXTRA_ARGS[@]}"
fi
