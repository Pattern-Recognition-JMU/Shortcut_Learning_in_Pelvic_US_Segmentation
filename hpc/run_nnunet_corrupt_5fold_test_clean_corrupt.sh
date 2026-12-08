#!/bin/bash
#SBATCH --job-name=nnunet_corr5_test
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --array=0-9%5
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=nnunet_corr5_test_%A_%a.out
#SBATCH --error=nnunet_corr5_test_%A_%a.err

set -euo pipefail

if [[ ${PFUS_SKIP_CONDA:-0} != 1 ]]; then
    source "${PFUS_CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
    conda activate "${PFUS_NNUNET_ENV:-nnunet_py311}"
fi

BASE="${PFUS_WORK_ROOT:?Set PFUS_WORK_ROOT to the absolute project work directory}"
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
METRIC_SCRIPT="$REPO_ROOT/evaluation/compute_folder_dice_simple.py"

export nnUNet_raw="$BASE/swin_data"
export nnUNet_preprocessed="$BASE/nnUNet/nnUNet_preprocessed"
export nnUNet_results="$BASE/nnUNet/nnUNet_results"

CLEAN_DS="$BASE/swin_data/Dataset006_PFUS1_AnusRectumUterus_Clean_RGB"
CORR_DS="$BASE/swin_data/Dataset003_PFUS1_AnusRectumUterus_Corrupt_RGB"

if [ -z "$CLEAN_DS" ]; then
  echo "ERROR: Clean Dataset006 not found in $BASE/swin_data"
  exit 1
fi

if [ -z "$CORR_DS" ]; then
  echo "ERROR: Corrupt Dataset003 not found in $BASE/swin_data"
  exit 1
fi

TASK="${SLURM_ARRAY_TASK_ID}"
FOLD=$((TASK / 2))

if [ $((TASK % 2)) -eq 0 ]; then
  TESTNAME="clean"
  TEST_DS="$CLEAN_DS"
else
  TESTNAME="corrupt"
  TEST_DS="$CORR_DS"
fi

MODEL_DIR="$nnUNet_results/Dataset003_PFUS1_AnusRectumUterus_Corrupt_RGB/nnUNetTrainer__nnUNetPlans__2d/fold_$FOLD"

if [ ! -f "$MODEL_DIR/checkpoint_final.pth" ]; then
  echo "ERROR: missing checkpoint_final.pth:"
  echo "$MODEL_DIR/checkpoint_final.pth"
  exit 1
fi

IMG_DIR="$TEST_DS/imagesTs"
GT_DIR="$TEST_DS/labelsTs"

if [ ! -d "$IMG_DIR" ]; then
  echo "ERROR: missing imagesTs:"
  echo "$IMG_DIR"
  exit 1
fi

if [ ! -d "$GT_DIR" ]; then
  echo "ERROR: missing labelsTs:"
  echo "$GT_DIR"
  exit 1
fi

if [ ! -f "$METRIC_SCRIPT" ]; then
  echo "ERROR: Missing metric script: $METRIC_SCRIPT"
  echo "Submit from the repository root or export REPO_ROOT."
  exit 1
fi

OUT_ROOT="$BASE/nnunet_eval/corrupt_trained_5fold_on_clean_and_corrupt"
PRED_DIR="$OUT_ROOT/$TESTNAME/fold$FOLD/predictions"
METRIC_DIR="$OUT_ROOT/$TESTNAME/fold$FOLD"

if [ -d "$PRED_DIR" ] && [ -n "$(find "$PRED_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  echo "ERROR: Prediction directory is not empty: $PRED_DIR"
  exit 1
fi

mkdir -p "$PRED_DIR"

echo "Host: $(hostname)"
echo "Job: $SLURM_JOB_ID"
echo "Task: $TASK"
echo "Fold: $FOLD"
echo "Test: $TESTNAME"
echo "Input images: $IMG_DIR"
echo "GT labels: $GT_DIR"
echo "Pred dir: $PRED_DIR"
echo "Model dir: $MODEL_DIR"
echo "Start: $(date)"

nvidia-smi || true

nnUNetv2_predict \
  -i "$IMG_DIR" \
  -o "$PRED_DIR" \
  -d 003 \
  -c 2d \
  -f "$FOLD" \
  -tr nnUNetTrainer \
  -p nnUNetPlans \
  -chk checkpoint_final.pth

python "$METRIC_SCRIPT" \
  --gt "$GT_DIR" \
  --pred "$PRED_DIR" \
  --out_csv "$METRIC_DIR/case_metrics.csv" \
  --out_json "$METRIC_DIR/metrics.json"

echo "Finished: $(date)"
