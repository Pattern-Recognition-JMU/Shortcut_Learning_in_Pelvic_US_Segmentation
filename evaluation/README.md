# Evaluation and paper tables

Run the [Slurm inference jobs](../hpc/#inference) after training or with the [checkpoints used for the paper](../checkpoints/). The evaluation scripts write per-frame Dice scores to `case_metrics.csv`. The `metrics.json` files summarize scores across frames; they do not contain the patient-weighted results reported in the paper.

- `eval_swin_nnunetaug_testset.py` runs SwinUNETR inference and computes Dice for one fold and one test condition. The same script evaluates clean, overlay-augmented, and randomized-caliper inputs.
- `compute_folder_dice_simple.py` computes Dice from saved predictions and their matching reference masks. If an organ is absent from both masks, its Dice is undefined and excluded from the frame mean.
- `paper_tables.py` checks that all expected test cases are present and computes the patient-weighted results. It reads `case_metrics.csv` with `case_id` (or `case`), `anus_dice`, `rectum_dice`, and `uterus_dice` in each fold directory. If no CSV is present, it can read nnU-Net's `summary.json` with `metric_per_case`. If the CSV includes `mean_fg_dice`, the script checks it against the per-organ scores.

Run these commands from the repository root:

```bash
# Recalculate the tables from the saved patient-weighted fold scores.
# No dataset, model weights, or ML libraries are required.
python evaluation/paper_tables.py --reference

# Recalculate the tables from per-frame Dice scores produced by the jobs.
python evaluation/paper_tables.py --work-root "$PFUS_WORK_ROOT" --out "$PFUS_WORK_ROOT/paper_tables.csv"
```

**Table 1** uses all 3,304 test frames and averages the defined foreground Dice scores for each frame. The absolute difference between the clean and overlay-augmented conditions is calculated before rounding.

**Table 2** uses uterus Dice on the same 1,178 frames under all three test conditions: clean, aligned, and randomized. The frames were selected because their overlay-augmented versions contain an anatomy-aligned uterus caliper. The case list is in [splits/uterus_caliper_case_ids.txt](../splits/uterus_caliper_case_ids.txt).

For both tables, frame scores are first averaged within each patient. The 22 patient means are then given equal weight within each fold. The tables report the mean and sample standard deviation across the five fold-specific models.
