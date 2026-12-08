#!/bin/bash
#SBATCH --job-name=d003_5cv
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --array=0-4%1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=14:00:00
#SBATCH --output=d003_5cv_%A_%a.out
#SBATCH --error=d003_5cv_%A_%a.err

set -euo pipefail

if [[ ${PFUS_SKIP_CONDA:-0} != 1 ]]; then
    source "${PFUS_CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
    conda activate "${PFUS_NNUNET_ENV:-nnunet_py311}"
fi

BASE="${PFUS_WORK_ROOT:?Set PFUS_WORK_ROOT to the absolute project work directory}"

export nnUNet_raw="$BASE/swin_data"
export nnUNet_preprocessed="$BASE/nnUNet/nnUNet_preprocessed"
export nnUNet_results="$BASE/nnUNet/nnUNet_results"

DATASET_ID="003"
DATASET="Dataset003_PFUS1_AnusRectumUterus_Corrupt_RGB"
FOLD="$SLURM_ARRAY_TASK_ID"

RAW_DATASET="$nnUNet_raw/$DATASET"
PREPROCESSED_DATASET="$nnUNet_preprocessed/$DATASET"
MODEL_FOLD_DIR="$nnUNet_results/$DATASET/nnUNetTrainer__nnUNetPlans__2d/fold_${FOLD}"

if [ ! -d "$RAW_DATASET/imagesTr" ] || [ ! -d "$RAW_DATASET/labelsTr" ]; then
    echo "ERROR: Incomplete raw training dataset: $RAW_DATASET"
    exit 1
fi

if [ ! -d "$PREPROCESSED_DATASET" ]; then
    echo "ERROR: Missing preprocessed dataset: $PREPROCESSED_DATASET"
    exit 1
fi

if [ -d "$MODEL_FOLD_DIR" ]; then
    echo "ERROR: Fold directory already exists: $MODEL_FOLD_DIR"
    echo "Move or remove it explicitly before starting a new training run."
    exit 1
fi

echo "Host: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "Array task: $SLURM_ARRAY_TASK_ID"
echo "Fold: $FOLD"
echo "nnUNet_raw: $nnUNet_raw"
echo "nnUNet_preprocessed: $nnUNet_preprocessed"
echo "nnUNet_results: $nnUNet_results"
echo "Start: $(date)"

nvidia-smi || true

nnUNetv2_train "$DATASET_ID" 2d "$FOLD" -tr nnUNetTrainer

echo "Finished fold $FOLD: $(date)"
