#!/bin/bash
#SBATCH --job-name=nnunet_foldtest
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --array=0-9%5
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=nnunet_foldtest_%A_%a.out
#SBATCH --error=nnunet_foldtest_%A_%a.err

set -euo pipefail

if [[ ${PFUS_SKIP_CONDA:-0} != 1 ]]; then
    source "${PFUS_CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
    conda activate "${PFUS_NNUNET_ENV:-nnunet_py311}"
fi

BASE="${PFUS_WORK_ROOT:?Set PFUS_WORK_ROOT to the absolute project work directory}"

export nnUNet_raw="$BASE/swin_data"
export nnUNet_preprocessed="$BASE/nnUNet/nnUNet_preprocessed"
export nnUNet_results="$BASE/nnUNet/nnUNet_results"

RAWBASE="$BASE/swin_data"
CLEAN_DS="$RAWBASE/Dataset006_PFUS1_AnusRectumUterus_Clean_RGB"
CORR_DS="$RAWBASE/Dataset003_PFUS1_AnusRectumUterus_Corrupt_RGB"

OUTBASE="$BASE/nnunet_eval/clean5fold_on_clean_and_corrupt"

TASK="${SLURM_ARRAY_TASK_ID}"

if [ "$TASK" -lt 5 ]; then
  TESTSET="clean"
  FOLD="$TASK"
  INPUT="$CLEAN_DS/imagesTs"
  LABELS="$CLEAN_DS/labelsTs"
else
  TESTSET="corrupt"
  FOLD=$((TASK - 5))
  INPUT="$CORR_DS/imagesTs"
  LABELS="$CORR_DS/labelsTs"
fi

PREDOUT="$OUTBASE/$TESTSET/fold$FOLD"

MODEL_ROOT="$nnUNet_results/Dataset006_PFUS1_AnusRectumUterus_Clean_RGB"
MODEL_DIR="$MODEL_ROOT/nnUNetTrainerEarlyStopping__nnUNetPlans__2d"
TRAINER="nnUNetTrainerEarlyStopping"
PLANS="nnUNetPlans"
CONFIG="2d"

echo "Host: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "Array task: $TASK"
echo "Testset: $TESTSET"
echo "Fold: $FOLD"
echo "Input: $INPUT"
echo "Labels: $LABELS"
echo "Predout: $PREDOUT"
echo "nnUNet_results: $nnUNet_results"
echo "Model root: $MODEL_ROOT"
echo "Model dir: $MODEL_DIR"
echo "Trainer: $TRAINER"
echo "Plans: $PLANS"
echo "Config: $CONFIG"

if [ ! -d "$INPUT" ]; then
  echo "Missing input folder: $INPUT"
  exit 1
fi

if [ ! -d "$LABELS" ]; then
  echo "Missing labels folder: $LABELS"
  exit 1
fi

if [ ! -f "$MODEL_DIR/fold_$FOLD/checkpoint_best.pth" ]; then
  echo "Missing checkpoint: $MODEL_DIR/fold_$FOLD/checkpoint_best.pth"
  exit 1
fi

if [ -d "$PREDOUT" ] && [ -n "$(find "$PREDOUT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  echo "ERROR: Prediction directory is not empty: $PREDOUT"
  exit 1
fi

mkdir -p "$PREDOUT"

nnUNetv2_predict \
  -i "$INPUT" \
  -o "$PREDOUT" \
  -d 006 \
  -c "$CONFIG" \
  -f "$FOLD" \
  -tr "$TRAINER" \
  -p "$PLANS" \
  -chk checkpoint_best.pth

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
python "$REPO_ROOT/evaluation/compute_folder_dice_simple.py" \
  --gt "$LABELS" --pred "$PREDOUT" \
  --out_csv "$PREDOUT/case_metrics.csv" --out_json "$PREDOUT/metrics.json"

echo "Finished: $(date)"
