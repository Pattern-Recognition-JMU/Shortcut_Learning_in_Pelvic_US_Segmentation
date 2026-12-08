#!/bin/bash
#SBATCH --job-name=nn_corr_rand_exact
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --array=0-4%5
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=nn_corr_rand_exact_%A_%a.out
#SBATCH --error=nn_corr_rand_exact_%A_%a.err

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

TEST_DS="$BASE/swin_data/Dataset007_PFUS1_UterusOnly_RandomCalipers_RGB_EXACTSTYLE"

FOLD="$SLURM_ARRAY_TASK_ID"

IMG_DIR="$TEST_DS/imagesTs"
GT_DIR="$TEST_DS/labelsTs"

MODEL_DIR="$nnUNet_results/Dataset003_PFUS1_AnusRectumUterus_Corrupt_RGB/nnUNetTrainer__nnUNetPlans__2d/fold_$FOLD"

if [ ! -f "$MODEL_DIR/checkpoint_final.pth" ]; then
    echo "ERROR: Missing checkpoint:"
    echo "$MODEL_DIR/checkpoint_final.pth"
    exit 1
fi

if [ ! -d "$IMG_DIR" ]; then
    echo "ERROR: Missing imagesTs: $IMG_DIR"
    exit 1
fi

if [ ! -d "$GT_DIR" ]; then
    echo "ERROR: Missing labelsTs: $GT_DIR"
    exit 1
fi

if [ ! -f "$METRIC_SCRIPT" ]; then
    echo "ERROR: Missing metric script: $METRIC_SCRIPT"
    echo "Submit from the repository root or export REPO_ROOT."
    exit 1
fi

OUT_ROOT="$BASE/nnunet_eval/corrupt_trained_5fold_on_random_EXACTSTYLE"
PRED_DIR="$OUT_ROOT/fold$FOLD/predictions"
METRIC_DIR="$OUT_ROOT/fold$FOLD"

if [ -d "$PRED_DIR" ] && [ -n "$(find "$PRED_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    echo "ERROR: Prediction directory is not empty: $PRED_DIR"
    exit 1
fi

mkdir -p "$PRED_DIR"

echo "========================================"
echo "Model: nnU-Net corrupt-trained"
echo "Fold: $FOLD"
echo "Input: $IMG_DIR"
echo "Labels: $GT_DIR"
echo "Checkpoint: checkpoint_final.pth"
echo "Output: $PRED_DIR"
echo "========================================"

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

echo "Finished corrupt-trained fold $FOLD: $(date)"
