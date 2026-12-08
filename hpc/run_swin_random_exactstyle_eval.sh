#!/bin/bash
#SBATCH --job-name=swin_rand_exact
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --array=0-9
#SBATCH --output=swin_rand_exact_%A_%a.out
#SBATCH --error=swin_rand_exact_%A_%a.err

set -euo pipefail

if [[ ${PFUS_SKIP_CONDA:-0} != 1 ]]; then
    source "${PFUS_CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
    conda activate "${PFUS_SWIN_ENV:-swin_py311}"
fi

BASE="${PFUS_WORK_ROOT:?Set PFUS_WORK_ROOT to the absolute project work directory}"
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
EVAL_SCRIPT="$REPO_ROOT/evaluation/eval_swin_nnunetaug_testset.py"
DATASET="$BASE/swin_data/Dataset007_PFUS1_UterusOnly_RandomCalipers_RGB_EXACTSTYLE"

TASK="$SLURM_ARRAY_TASK_ID"

if [ "$TASK" -lt 5 ]; then
    MODEL="clean"
    FOLD="$TASK"
    MODEL_ROOT="$BASE/swin_results/clean_rgb_5fold_nnunet_aug"
    OUT_ROOT="$BASE/swin_results/clean_rgb_5fold_nnunet_aug_eval/random_uterus_calipers_EXACTSTYLE"
else
    MODEL="corrupt"
    FOLD="$((TASK - 5))"
    MODEL_ROOT="$BASE/swin_results/corrupt_rgb_5fold_nnunet_aug_v2"
    OUT_ROOT="$BASE/swin_results/corrupt_rgb_5fold_nnunet_aug_v2_eval/random_uterus_calipers_EXACTSTYLE"
fi

CHECKPOINT="$MODEL_ROOT/fold${FOLD}/checkpoint_best.pth"
OUTPUT_DIR="$OUT_ROOT/fold${FOLD}"

if [ ! -f "$EVAL_SCRIPT" ]; then
    echo "ERROR: Missing evaluation script: $EVAL_SCRIPT"
    echo "Submit from the repository root or export REPO_ROOT."
    exit 1
fi

if [ ! -d "$DATASET/imagesTs" ] || [ ! -d "$DATASET/labelsTs" ]; then
    echo "ERROR: Incomplete Dataset007: $DATASET"
    exit 1
fi

if [ ! -f "$CHECKPOINT" ]; then
    echo "ERROR: Missing checkpoint: $CHECKPOINT"
    exit 1
fi

if [ -e "$OUTPUT_DIR/case_metrics.csv" ] || [ -e "$OUTPUT_DIR/metrics.json" ]; then
    echo "ERROR: Evaluation output already exists: $OUTPUT_DIR"
    exit 1
fi

echo "========================================"
echo "Model: $MODEL"
echo "Fold: $FOLD"
echo "Dataset: $DATASET"
echo "Checkpoint: $CHECKPOINT"
echo "Output: $OUTPUT_DIR"
echo "========================================"

python "$EVAL_SCRIPT" \
    --data_root "$DATASET" \
    --checkpoint "$CHECKPOINT" \
    --output_dir "$OUTPUT_DIR" \
    --testset "random_exactstyle" \
    --fold "$FOLD" \
    --image_height 512 \
    --image_width 768 \
    --feature_size 24

echo "Finished $MODEL fold $FOLD"
