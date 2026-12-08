#!/bin/bash
#SBATCH --job-name=swin_corr_aug2_eval
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --array=0-9%5
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=swin_corr_aug2_eval_%A_%a.out
#SBATCH --error=swin_corr_aug2_eval_%A_%a.err

set -euo pipefail

if [[ ${PFUS_SKIP_CONDA:-0} != 1 ]]; then
    source "${PFUS_CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
    conda activate "${PFUS_SWIN_ENV:-swin_py311}"
fi

BASE="${PFUS_WORK_ROOT:?Set PFUS_WORK_ROOT to the absolute project work directory}"
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
EVAL_SCRIPT="$REPO_ROOT/evaluation/eval_swin_nnunetaug_testset.py"

TASK="$SLURM_ARRAY_TASK_ID"

if [ "$TASK" -lt 5 ]; then
    TESTSET="clean"
    FOLD="$TASK"
    DATA_ROOT="$BASE/swin_data/Dataset006_PFUS1_AnusRectumUterus_Clean_RGB"
else
    TESTSET="corrupt"
    FOLD=$((TASK - 5))
    DATA_ROOT="$BASE/swin_data/Dataset003_PFUS1_AnusRectumUterus_Corrupt_RGB"
fi

CHECKPOINT="$BASE/swin_results/corrupt_rgb_5fold_nnunet_aug_v2/fold${FOLD}/checkpoint_best.pth"
OUTPUT_DIR="$BASE/swin_results/corrupt_rgb_5fold_nnunet_aug_v2_eval/$TESTSET/fold${FOLD}"

if [ ! -f "$EVAL_SCRIPT" ]; then
    echo "ERROR: Missing evaluation script: $EVAL_SCRIPT"
    echo "Submit from the repository root or export REPO_ROOT."
    exit 1
fi

if [ ! -d "$DATA_ROOT/imagesTs" ] || [ ! -d "$DATA_ROOT/labelsTs" ]; then
    echo "ERROR: Incomplete test dataset: $DATA_ROOT"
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

echo "Host: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "Array task: $TASK"
echo "Testset: $TESTSET"
echo "Fold: $FOLD"
echo "Data root: $DATA_ROOT"
echo "Checkpoint: $CHECKPOINT"
echo "Output dir: $OUTPUT_DIR"
echo "Start: $(date)"

python "$EVAL_SCRIPT" \
    --data_root "$DATA_ROOT" \
    --checkpoint "$CHECKPOINT" \
    --output_dir "$OUTPUT_DIR" \
    --testset "$TESTSET" \
    --fold "$FOLD" \
    --image_height 512 \
    --image_width 768 \
    --feature_size 24

echo "Finished: $(date)"
