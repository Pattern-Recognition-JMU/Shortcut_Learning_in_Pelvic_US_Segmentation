# Paper table references

`paper_table_fold_reference.csv` contains 100 patient-weighted Dice scores: 40 for Table 1 and 60 for Table 2. Each row represents one model configuration, test condition, and fold. The file contains no per-frame or per-patient scores.

From the repository root, run:

```bash
python evaluation/paper_tables.py --reference
```

This recalculates the means and sample standard deviations across the five folds, as well as the absolute differences reported in Table 1. No dataset, model weights, or inference are required.