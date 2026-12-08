# Software environment

The experiments use Python 3.11.15 and PyTorch 2.5.1 with the CUDA 12.1 build. The segmentation models use nnU-Net 2.8.0 and MONAI 1.6.0 (SwinUNETR).

## Linux setup

From the repository root, run:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

GPU training and inference require a compatible NVIDIA driver.

## Package versions and Slurm

`requirements-nnunet-full.txt` and `requirements-swin-full.txt` record the package versions in the respective experiment environments. Use them as version references. For installation, follow the steps above.

For cluster jobs, see the [Slurm instructions](../hpc/). To run the jobs with an environment you have already activated, set `export PFUS_SKIP_CONDA=1` before submitting them.