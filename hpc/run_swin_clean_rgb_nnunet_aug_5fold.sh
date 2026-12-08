#!/bin/bash
#SBATCH --job-name=swin_nnunetaug
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --array=0-4%5
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=23:59:00
#SBATCH --output=swin_nnunetaug_%A_%a.out
#SBATCH --error=swin_nnunetaug_%A_%a.err

set -euo pipefail

if [[ ${PFUS_SKIP_CONDA:-0} != 1 ]]; then
    source "${PFUS_CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
    conda activate "${PFUS_SWIN_ENV:-swin_py311}"
fi

BASE="${PFUS_WORK_ROOT:?Set PFUS_WORK_ROOT to the absolute project work directory}"
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
TRAIN_SCRIPT="$REPO_ROOT/training/train_swin_pfus_nnunet_aug.py"

FOLD="${SLURM_ARRAY_TASK_ID}"

DATA_ARCHIVE="$BASE/archives/Dataset006_CleanRGB_raw.tar.gz"
DATA_PARENT="$BASE/swin_data"
DATA_ROOT="$DATA_PARENT/Dataset006_PFUS1_AnusRectumUterus_Clean_RGB"

OUT_ROOT="$BASE/swin_results/clean_rgb_5fold_nnunet_aug"
OUT_DIR="$OUT_ROOT/fold${FOLD}"

mkdir -p "$DATA_PARENT"
mkdir -p "$OUT_ROOT"

if [ ! -f "$TRAIN_SCRIPT" ]; then
  echo "ERROR: Missing training script: $TRAIN_SCRIPT"
  echo "Submit from the repository root or export REPO_ROOT."
  exit 1
fi

if [ ! -f "$DATA_ARCHIVE" ] && [ ! -d "$DATA_ROOT" ]; then
  echo "ERROR: Missing dataset and archive: $DATA_ARCHIVE"
  exit 1
fi

if [ -d "$OUT_DIR" ] && [ -n "$(find "$OUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  echo "ERROR: Output directory is not empty: $OUT_DIR"
  echo "Move or remove it explicitly before starting a new training run."
  exit 1
fi

if [ ! -d "$DATA_ROOT" ]; then
  echo "Extracting Dataset006 clean RGB..."
  tar -xzf "$DATA_ARCHIVE" -C "$DATA_PARENT"
fi

echo "Host: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "Array task: $SLURM_ARRAY_TASK_ID"
echo "Fold: $FOLD"
echo "Data root: $DATA_ROOT"
echo "Output dir: $OUT_DIR"

python "$TRAIN_SCRIPT" \
  --data_root "$DATA_ROOT" \
  --output_dir "$OUT_DIR" \
  --fold "$FOLD" \
  --n_folds 5 \
  --epochs 300 \
  --patience 50 \
  --min_epochs 50 \
  --batch_size 1 \
  --steps_per_epoch 250 \
  --val_batches 50 \
  --num_workers 8 \
  --image_height 512 \
  --image_width 768 \
  --feature_size 24 \
  --lr 1e-4 \
  --weight_decay 1e-5 \
  --seed 42

echo "Finished fold $FOLD at $(date)"
