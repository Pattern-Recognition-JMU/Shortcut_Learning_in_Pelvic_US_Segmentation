# Generate the benchmark datasets

Obtain authorized access to PFUS1 and place the source data in a directory with one subdirectory per patient, each containing PNG frames and the corresponding JSON polygon annotations with the same filename stems. The source layout is detailed in [docs/DATASETS.md](../docs/DATASETS.md).

From the repository root, set these paths to directories on your machine:

```bash
export PFUS1_SOURCE=/absolute/path/to/PFUS1/data
export PFUS_WORK_ROOT=/absolute/path/to/pfus-work
export nnUNet_raw="$PFUS_WORK_ROOT/swin_data"
mkdir -p "$nnUNet_raw"

python data_generation/generate_clean_dataset.py
python data_generation/generate_corrupt_dataset.py
python data_generation/generate_random_caliper_testset.py
python splits/audit_dataset_splits.py
```

Use a fresh output directory the first time. The generators refuse to overwrite existing dataset directories. Dataset007 must be generated after Dataset006.

| Dataset | Images | Purpose |
| --- | ---: | --- |
| 006 clean RGB | 11,342 train / 3,304 test | Frames without synthetic overlays |
| 003 overlay-augmented RGB | 11,342 train / 3,304 test | The same frames with synthetic overlays |
| 007 randomized uterus calipers | 3,304 test | The clean test frames with counterfactual uterus calipers |

The three foreground classes are Anus (1), Rectum (2), and Uterus (3); background is 0. For Dataset003, each organ can have no overlay (N), a letter label (C), or an anatomy-aligned caliper (A). The generator uses seed 42 and samples from the 26 combinations excluding N-N-N. It writes case-wise `corruption_info.json` into Dataset003. Recorded split and aggregate count metadata are in `metadata/`.

Dataset007 uses the bundled coordinates for all 3,304 test frames. The two endpoints of the main axis were sampled as follows: both from the uterus mask (1,120 frames), one from the mask and one from the image (1,074), or both from the image (1,110). The perpendicular crossbar is derived from the main axis. The script checks that the saved case IDs match the clean test set before processing. Table 2 uses the same 1,178 frames in all three test conditions, selected because their overlay-augmented versions contain an anatomy-aligned uterus caliper.