# Model training

| File | Purpose |
| --- | --- |
| `train_swin_pfus_nnunet_aug.py` | Train 2D SwinUNETR with nnU-Net-style augmentation. |
| `nnUNetTrainerEarlyStopping.py` | Add validation-based early stopping to the clean nnU-Net training configuration. |

See [environment/](../environment/) for dependencies and [hpc/](../hpc/) for dataset preparation and job submission.

## Fold construction

Both architectures use five frame-level folds. Within each architecture, the clean and overlay-augmented runs use the same fold assignments. nnU-Net uses the JSON files in [splits/](../splits/). SwinUNETR sorts the training frames by filename and assigns a frame to validation for fold `k` when `index % 5 == k`.

Frames from the same patient can therefore appear in both training and validation within a fold. The held-out test patients are separate from all training and validation patients.

## SwinUNETR

The model takes RGB images and predicts four classes: background, anus, rectum, and uterus. Gradient checkpointing is enabled.

| Parameter | Value |
| --- | --- |
| Input size (height × width) | 512 × 768 |
| Feature size | 24 |
| Maximum epochs | 300 |
| Batch size | 1 |
| Training steps per epoch | 250 |
| Validation batches per epoch | First 50 |
| Optimizer | AdamW |
| Learning rate | `1e-4` |
| Weight decay | `1e-5` |
| Loss | Dice + cross-entropy, including background |
| Early stopping | After at least 50 epochs, with a patience of 50 epochs |
| Base seed | 42 |

Training augmentation includes rotation, scaling, horizontal and vertical mirroring, Gaussian noise and blur, brightness and contrast adjustments, simulated low resolution, and gamma adjustments with and without intensity inversion. Validation and inference do not use training augmentation. Augmentation uses time-based randomness, so the base seed alone does not reproduce an identical run.

Each fold writes `history.csv`, `checkpoint_best.pth`, and `checkpoint_final.pth`. Test evaluation uses `checkpoint_best.pth`, selected by the highest mean foreground Dice on the validation batches.

## nnU-Net

The clean configuration (Dataset006) uses `nnUNetTrainerEarlyStopping` with a maximum of 1,000 epochs. It monitors the exponential moving average of the validation foreground Dice, with a minimum improvement of `1e-4`, a minimum of 250 epochs, and a patience of 100 epochs. The overlay-augmented configuration (Dataset003) uses the standard `nnUNetTrainer`.

Test evaluation uses `checkpoint_best.pth` for clean-trained nnU-Net and `checkpoint_final.pth` for overlay-trained nnU-Net.
