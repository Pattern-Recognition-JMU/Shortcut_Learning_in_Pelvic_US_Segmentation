# Following the Dotted Line

Code accompanying **Benchmarking Annotation-Based Shortcut Learning in Pelvic Ultrasound Segmentation** (BVM 2027). The benchmark compares nnU-Net and SwinUNETR models trained on clean or overlay-augmented images and evaluated on matched pelvic ultrasound frames. This repository provides the code and reference scores for reproducing the paper’s quantitative results.

## Verify the paper tables without a GPU

From the repository root, run with Python 3.11:

```bash
python evaluation/paper_tables.py --reference
```

This recalculates Tables 1 and 2 from the **100 patient-weighted fold scores** in `results/paper_table_fold_reference.csv`. No dataset, model weights, or inference are required. Use `--out path/to/tables.csv` to save the unrounded means and sample standard deviations.

## Reproduce the quantitative experiments

1. Obtain the PFUS1 images and polygon annotations from the dataset provider using the dataset reference in the paper. See [dataset layout and availability](docs/DATASETS.md).
2. Set up Python 3.11 and install the dependencies listed in [environment/](environment/). Configure the data paths and generate the clean, overlay-augmented, and randomized-caliper datasets using the [data generation instructions](data_generation/).
3. Follow the [training and Slurm instructions](hpc/) to plan and preprocess the nnU-Net datasets and train both architectures on clean and overlay-augmented images. If you already have the required model weights, you can skip training. See the [checkpoint inventory](checkpoints/).
4. Run the [evaluation jobs](hpc/#inference), then regenerate the tables:

   ```bash
   python evaluation/paper_tables.py --work-root "$PFUS_WORK_ROOT" --out "$PFUS_WORK_ROOT/paper_tables.csv"
   ```

   The script expects results for the complete held-out test cohort for every model, fold, and test condition. See [evaluation/](evaluation/) for the required formats and aggregation details.

## What is included

- [Data generation scripts](data_generation/) and case-wise coordinates for the randomized uterus calipers.
- [Training code](training/) for SwinUNETR, including its nnU-Net-style training augmentation, and the custom early-stopping nnU-Net trainer. The nnU-Net plans are in `metadata/nnunet/`.
- [Slurm jobs](hpc/), [evaluation scripts](evaluation/), and the fold definitions and matched uterus case list in [splits/](splits/).
- [Fold-level reference scores](results/) for Tables 1 and 2.

PFUS1 images, segmentation masks, model weights, and patient-level scores are not distributed with this repository.

## Split and aggregation

PFUS1 contains 14,646 frames from 110 patients. The patient split uses seed 42 and assigns 11,342 frames from 88 patients to training and validation and 3,304 frames from 22 separate patients to testing. The five internal validation folds are frame-level, so frames from the same patient may appear in both training and validation within a fold. nnU-Net uses the supplied fold lists, while SwinUNETR constructs its folds from the sorted cases. Both training variants of each architecture use the same fold assignments.

Table 1 reports mean foreground Dice across the valid foreground classes for each frame. Table 2 reports uterus Dice on 1,178 matched test frames whose overlay-augmented versions contain an anatomy-aligned uterus caliper. The same 1,178 frames are used for all three test conditions in Table 2.

For each model, fold, and test condition, frame scores are first averaged within each patient and then across patients with equal weight. The tables report the mean and sample standard deviation across five fold-specific models evaluated on the same held-out test patients.