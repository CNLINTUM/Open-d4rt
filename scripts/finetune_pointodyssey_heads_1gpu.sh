#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODEL_CONFIG="${MODEL_CONFIG:-checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG/model.yaml}"
INIT_CKPT="${INIT_CKPT:-checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG/opend4rt.ckpt}"
TRAIN_CONFIG="${TRAIN_CONFIG:-configs/train_effective.yaml}"
POINTODYSSEY_ROOT="${POINTODYSSEY_ROOT:-data/pointodyssey/v2}"
OUTPUT_DIR="${OUTPUT_DIR:-output/local_pointodyssey_heads}"
TOTAL_STEPS="${TOTAL_STEPS:-200}"
QUERIES_PER_CLIP="${QUERIES_PER_CLIP:-64}"
DRY_RUN="${DRY_RUN:-0}"

cmd=(
  python train.py
  --model-config "$MODEL_CONFIG"
  --train-config "$TRAIN_CONFIG"
  --init-model "$INIT_CKPT"
  --override "train.experiment.name=local_pointodyssey_heads"
  --override "train.experiment.output_dir=$OUTPUT_DIR"
  --override "train.finetune.mode=heads"
  --override "train.runtime.mixed_precision=true"
  --override "train.runtime.train_batch_size=1"
  --override "train.runtime.val_batch_size=1"
  --override "train.runtime.train_num_workers=0"
  --override "train.runtime.val_num_workers=0"
  --override "train.runtime.persistent_workers=false"
  --override "train.data.clip_frames=32"
  --override "train.data.train_dataset_mixture=[pointodyssey]"
  --override "train.data.val_dataset_mixture=[pointodyssey]"
  --override "train.data.pointodyssey.root=$POINTODYSSEY_ROOT"
  --override "train.train_sampling.queries_per_clip=$QUERIES_PER_CLIP"
  --override "train.optimizer.learning_rate.warmup_steps=20"
  --override "train.optimizer.learning_rate.peak_lr=1.0e-4"
  --override "train.optimizer.learning_rate.final_lr=1.0e-5"
  --override "train.schedule.total_steps=$TOTAL_STEPS"
  --override "train.checkpoint.save_every_steps=50"
  --override "train.checkpoint.step_save_every_steps=50"
  --override "train.checkpoint.auto_eval_worldtrack_step.enabled=false"
  --override "train.logging.log_every_steps=5"
  --override "train.logging.validate_every_steps=25"
  --override "train.logging.validate_max_batches_global=8"
  --override "train.logging.validate_max_samples_global=8"
  --override "train.logging.visualization.train_every_steps=25"
)

printf 'OpenD4RT local head-only adaptation command:\n'
printf '  %q' "${cmd[@]}"
printf '\n'

if [[ "$DRY_RUN" == "1" ]]; then
  exit 0
fi

[[ -f "$MODEL_CONFIG" ]] || { echo "Missing model config: $MODEL_CONFIG" >&2; exit 1; }
[[ -f "$INIT_CKPT" ]] || { echo "Missing released checkpoint: $INIT_CKPT" >&2; exit 1; }
[[ -d "$POINTODYSSEY_ROOT" ]] || {
  echo "Missing PointOdyssey data: $POINTODYSSEY_ROOT" >&2
  echo "See docs/dataset/pointodyssey.md for the expected layout." >&2
  exit 1
}

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${cmd[@]}"
