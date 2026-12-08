#!/bin/bash
#SBATCH --job-name=d006_5cv_es
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-4%1
#SBATCH --output=d006_5cv_es_%A_%a.out
#SBATCH --error=d006_5cv_es_%A_%a.err

set -euo pipefail

echo "Host: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "Array Job ID: $SLURM_ARRAY_JOB_ID"
echo "Fold: $SLURM_ARRAY_TASK_ID"
echo "Start: $(date)"

if [[ ${PFUS_SKIP_CONDA:-0} != 1 ]]; then
    source "${PFUS_CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
    conda activate "${PFUS_NNUNET_ENV:-nnunet_py311}"
fi

BASE="${PFUS_WORK_ROOT:?Set PFUS_WORK_ROOT to the absolute project work directory}"

DATASET_ID="006"
DATASET="Dataset006_PFUS1_AnusRectumUterus_Clean_RGB"
FOLD="$SLURM_ARRAY_TASK_ID"

RAW_ARCHIVE="$BASE/archives/Dataset006_CleanRGB_raw.tar.gz"
PRE_ARCHIVE="$BASE/archives/Dataset006_CleanRGB_preprocessed.tar.gz"

WORKDIR="/tmp/$USER/d006_5cv_es_${SLURM_ARRAY_JOB_ID}_${FOLD}"

cleanup() {
    if [[ "$WORKDIR" == /tmp/$USER/d006_5cv_es_* ]]; then
        echo "Cleaning temporary workdir: $WORKDIR"
        rm -rf "$WORKDIR"
    else
        echo "Unsafe WORKDIR, not deleting: $WORKDIR"
    fi
}
trap cleanup EXIT

mkdir -p "$WORKDIR/nnUNet/nnUNet_raw"
mkdir -p "$WORKDIR/nnUNet/nnUNet_preprocessed"

export nnUNet_raw="$WORKDIR/nnUNet/nnUNet_raw"
export nnUNet_preprocessed="$WORKDIR/nnUNet/nnUNet_preprocessed"
export nnUNet_results="$BASE/nnUNet/nnUNet_results"

MODEL_FOLD_DIR="$nnUNet_results/$DATASET/nnUNetTrainerEarlyStopping__nnUNetPlans__2d/fold_${FOLD}"

if [[ -d "$MODEL_FOLD_DIR" ]]; then
    echo "ERROR: Fold directory already exists:"
    echo "$MODEL_FOLD_DIR"
    echo "Stop to avoid overwriting or continuing an existing model."
    exit 1
fi

if [ ! -f "$RAW_ARCHIVE" ]; then
    echo "ERROR: Missing raw-data archive: $RAW_ARCHIVE"
    exit 1
fi

if [ ! -f "$PRE_ARCHIVE" ]; then
    echo "ERROR: Missing preprocessed-data archive: $PRE_ARCHIVE"
    exit 1
fi

echo "Extracting raw Dataset006..."
tar -xzf "$RAW_ARCHIVE" -C "$nnUNet_raw"

echo "Extracting preprocessed Dataset006..."
tar -xzf "$PRE_ARCHIVE" -C "$nnUNet_preprocessed"

echo "Training Dataset006 Clean RGB fold $FOLD with Early Stopping..."
nnUNetv2_train "$DATASET_ID" 2d "$FOLD" -tr nnUNetTrainerEarlyStopping

echo "Finished fold $FOLD"
echo "End: $(date)"
