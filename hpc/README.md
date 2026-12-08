# Training and inference on Slurm

Run all commands from the repository root. Set `PFUS_WORK_ROOT` to an absolute, writable directory. Use the same directory when [generating the benchmark datasets](../data_generation/).

```bash
export PFUS_WORK_ROOT=/absolute/path/to/pfus-work
export nnUNet_raw="$PFUS_WORK_ROOT/swin_data"
export nnUNet_preprocessed="$PFUS_WORK_ROOT/nnUNet/nnUNet_preprocessed"
export nnUNet_results="$PFUS_WORK_ROOT/nnUNet/nnUNet_results"
mkdir -p "$nnUNet_preprocessed" "$nnUNet_results" "$PFUS_WORK_ROOT/archives" "$PFUS_WORK_ROOT/logs"
```

The jobs default to the `nnunet_py311` and `swin_py311` Conda environments. Set `PFUS_CONDA_SH` if Conda is not installed under `$HOME/miniforge3`. Use `PFUS_NNUNET_ENV` and `PFUS_SWIN_ENV` to override the environment names. Alternatively, activate the environment required by the job and run `export PFUS_SKIP_CONDA=1` before submitting it. See [environment/](../environment/) for setup instructions.

Adjust the Slurm partition and GPU resource requests for your cluster. To keep logs outside the repository, pass `--output="$PFUS_WORK_ROOT/logs/%x-%A_%a.out"` and `--error="$PFUS_WORK_ROOT/logs/%x-%A_%a.err"` to `sbatch` before the script path.

## Prepare nnU-Net

In the nnU-Net environment, plan and preprocess the clean and overlay-augmented training datasets. Copy the supplied fold assignments into the preprocessed directories before creating the archives.

```bash
nnUNetv2_plan_and_preprocess -d 3 -c 2d --verify_dataset_integrity
nnUNetv2_plan_and_preprocess -d 6 -c 2d --verify_dataset_integrity

clean=Dataset006_PFUS1_AnusRectumUterus_Clean_RGB
aug=Dataset003_PFUS1_AnusRectumUterus_Corrupt_RGB
cp splits/splits_final_clean.json "$nnUNet_preprocessed/$clean/splits_final.json"
cp splits/splits_final_corrupt.json "$nnUNet_preprocessed/$aug/splits_final.json"

# The clean nnU-Net training job extracts these archives on the compute node.
tar -czf "$PFUS_WORK_ROOT/archives/Dataset006_CleanRGB_raw.tar.gz" -C "$nnUNet_raw" "$clean"
tar -czf "$PFUS_WORK_ROOT/archives/Dataset006_CleanRGB_preprocessed.tar.gz" -C "$nnUNet_preprocessed" "$clean"
```

Compare the generated plans with the plans in [`metadata/nnunet/`](../metadata/nnunet/). Install the custom early-stopping trainer in the nnU-Net environment. It is required for both training and inference with the clean nnU-Net configuration.

```bash
trainer_dir=$(python -c 'from pathlib import Path; import nnunetv2.training.nnUNetTrainer as m; print(Path(m.__file__).parent)')
cp training/nnUNetTrainerEarlyStopping.py "$trainer_dir/"
```

## Training

Submit one job array for each model and training dataset combination:

```bash
sbatch hpc/train_dataset006_cleanrgb_5fold_earlystop.sh
sbatch hpc/train_dataset003_corruptrgb_5fold.sh
sbatch hpc/run_swin_clean_rgb_nnunet_aug_5fold.sh
sbatch hpc/run_swin_corrupt_rgb_nnunet_aug_5fold_v2.sh
```

Each array trains folds 0–4. Checkpoints are written to `$nnUNet_results` for nnU-Net and `$PFUS_WORK_ROOT/swin_results` for SwinUNETR. Use empty fold output directories for a new training run. See [training/](../training/) for the model and training settings.

## Inference

Once all required [checkpoints](../checkpoints/) are available, submit the jobs for the clean and overlay-augmented test conditions:

```bash
sbatch hpc/run_nnunet_clean5fold_clean_corrupt_array.sh
sbatch hpc/run_nnunet_corrupt_5fold_test_clean_corrupt.sh
sbatch hpc/eval_swin_cleantrain_5fold_clean_and_corrupt.sh
sbatch hpc/eval_swin_corrupttrain_5fold_clean_and_corrupt.sh
```

Then submit the jobs for the randomized uterus caliper test set (Dataset007):

```bash
sbatch hpc/run_nnunet_clean_random_EXACTSTYLE.sh
sbatch hpc/run_nnunet_corrupt_random_EXACTSTYLE.sh
sbatch hpc/run_swin_random_exactstyle_eval.sh
```

The jobs write per-frame scores under `$PFUS_WORK_ROOT/nnunet_eval` and `$PFUS_WORK_ROOT/swin_results`. After all inference jobs have completed, calculate the [paper tables](../evaluation/):

```bash
python evaluation/paper_tables.py --work-root "$PFUS_WORK_ROOT"
```