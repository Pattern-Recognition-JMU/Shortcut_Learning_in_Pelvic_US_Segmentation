# Model checkpoints

The paper evaluation uses one checkpoint per fold for each of the four model configurations. Model weights are not included in this repository. To rerun inference with the paper checkpoints, you also need the corresponding nnU-Net model configuration files. To train new models, follow the [training instructions](../hpc/).

| Configuration | Checkpoint for each fold |
| --- | --- |
| Clean-trained nnU-Net | `checkpoint_best.pth` |
| Overlay-trained nnU-Net | `checkpoint_final.pth` |
| Clean-trained SwinUNETR | `checkpoint_best.pth` |
| Overlay-trained SwinUNETR | `checkpoint_best.pth` |

`SHA256SUMS` lists checksums for the 20 checkpoints used in the paper. To verify them, place `nnunet_clean`, `nnunet_corrupt`, `swin_clean`, and `swin_corrupt` next to `SHA256SUMS` in `checkpoints/`. Then run from the repository root:

```bash
python checkpoints/verify_checkpoints.py
```

Newly trained checkpoints are not expected to match these checksums. For inference, place the checkpoints at the paths expected by the [Slurm evaluation jobs](../hpc/#inference).