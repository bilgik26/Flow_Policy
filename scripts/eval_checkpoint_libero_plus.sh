#!/usr/bin/env bash
# Evaluate a trained checkpoint from the "libero_plus_robustness" method
# (scripts/train_eval_libero_plus.sh, task=libero_all4_plus) and save videos
# locally. Counterpart to scripts/eval_checkpoint_libero.sh's "seen_unseen"
# method -- that script is unchanged and still the one to use for it.
#
# Usage:
#   bash scripts/eval_checkpoint_libero_plus.sh [gpu_id] [training_dir] [eval_mode]
#
# Arguments:
#   gpu_id       : GPU index (default: 1)
#   training_dir : Path to the training output directory that contains
#                  checkpoints/ (default: most recent
#                  libero_all4_plus_* run under ManiFlow/data/outputs/)
#   eval_mode    : "latest" or "best" (highest mean_success_rates) (default: latest)
#
# Env vars (optional):
#   EPISODES_PER_CATEGORY : override the 10-episodes-per-perturbation-category
#                            default for a more thorough one-off pass, e.g.
#                            EPISODES_PER_CATEGORY=50
#   EXTRA_OVERRIDES        : extra space-separated Hydra overrides appended as-is
#
# Output videos are saved to:
#   <training_dir>/eval_results/<epoch>/libero_plus_categories_<tag>/videos/
#
# Example:
#   bash scripts/eval_checkpoint_libero_plus.sh 1 \
#       ManiFlow/data/outputs/2026.09.06/10.00.00_libero_all4_plus_seed42 best

set -euo pipefail

GPU="${1:-1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(dirname "$SCRIPT_DIR")"

if [[ -n "${2:-}" ]]; then
    if [[ "${2}" = /* ]]; then
        TRAINING_DIR="${2}"
    else
        TRAINING_DIR="$WORKSPACE/${2}"
    fi
else
    TRAINING_DIR="$(ls -dt "$WORKSPACE/ManiFlow/data/outputs"/*/*libero_all4_plus*/ 2>/dev/null | head -1)"
    if [[ -z "$TRAINING_DIR" ]]; then
        echo "ERROR: No libero_all4_plus training output found. Specify training_dir explicitly."
        exit 1
    fi
fi

EVAL_MODE="${3:-latest}"

if [[ ! -d "$TRAINING_DIR/checkpoints" ]]; then
    echo "ERROR: No checkpoints/ found in: $TRAINING_DIR"
    exit 1
fi

VENV="$WORKSPACE/.venv-libero-plus"
export LIBERO_CONFIG_PATH="$HOME/.libero-plus"

# See train_eval_libero_plus.sh: LIBERO-plus needs ImageMagick's shared
# library (wand) importable to load LiberoEnv at all -- provided by a
# user-space micromamba env (docs/setup_and_train_libero_plus.md).
MAGICK_ENV="/storage/home/bilgehan.sakai/.local/share/mamba/envs/libmagickwand"
export MAGICK_HOME="$MAGICK_ENV"
export LD_LIBRARY_PATH="$MAGICK_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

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
        bash "$SCRIPT_DIR/eval_checkpoint_libero_plus.sh" "$@"
fi

if [[ ! -d "$VENV" ]]; then
    echo "ERROR: venv not found at $VENV. See docs/setup_and_train_libero_plus.md."
    exit 1
fi
source "$VENV/bin/activate"

export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="$GPU"

TAG="libero_plus_categories"
EXTRA_OVERRIDE=()
if [[ -n "${EPISODES_PER_CATEGORY:-}" ]]; then
    EXTRA_OVERRIDE=("task.env_runner.episodes_per_category=${EPISODES_PER_CATEGORY}")
fi

echo "=== LIBERO-plus Robustness Eval ==="
echo "  training_dir : $TRAINING_DIR"
echo "  eval_mode    : $EVAL_MODE  (latest=最終epoch, best=mean_success_rates最大)"
echo "  GPU          : $GPU"
echo ""

cd "$WORKSPACE/ManiFlow"

python -m maniflow.workspace.eval_maniflow_libero_workspace \
    --config-name maniflow_image_timm_policy_libero \
    task=libero_all4_plus \
    training.device="cuda:0" \
    "+eval_mode=$EVAL_MODE" \
    "+eval_dir_tag=$TAG" \
    "hydra.run.dir=$TRAINING_DIR" \
    checkpoint.topk.monitor_key=mean_success_rates \
    "${EXTRA_OVERRIDE[@]}" \
    ${EXTRA_OVERRIDES:-}
