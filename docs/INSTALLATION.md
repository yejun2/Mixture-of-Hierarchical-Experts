# Installation

Use Linux, a CUDA-capable NVIDIA GPU, Python 3.11 and the pinned runtime in
`requirements.txt`. Release validation uses PyTorch 2.4.1+cu124, Triton 3.0.0,
and an RTX A6000. The CUDA extensions need a CUDA 12.4 toolkit and a compatible
C++ compiler; the Conda environment specifies GCC/G++ 11.

This historical runtime has known dependency security advisories. Read
[SECURITY.md](../SECURITY.md) before installing or loading model files. It is
intended for trusted research reproduction; a modernized security environment
has not been validated against the reported results.

```bash
conda env create -f environment.yml
conda activate moh
export CUDA_HOME="$CONDA_PREFIX"
CAUSAL_CONV1D_FORCE_BUILD=TRUE python -m pip install --no-build-isolation -e ./dis_causal_conv1d
MAMBA_FORCE_BUILD=TRUE python -m pip install --no-build-isolation -e ./dis_mamba
python tests/check_release.py
python tests/check_models.py
```

The two editable installations deliberately point to the vendored source.
`dis_mamba` contains project-specific scan support; installing an unrelated
version of `mamba-ssm` can change behavior. Both extension setup scripts support
source builds. The commands force local compilation to avoid substituting a
downloaded upstream wheel for these project-specific native sources.

`requirements.txt` records versions from the environment used for integration
validation. A fresh environment installation has not yet been independently
validated. In particular, compiler availability and extension compilation
must be checked on the target machine.

The first image generation downloads `stabilityai/sd-vae-ft-ema` unless a local
VAE directory is supplied. FID requires torch-fidelity's Inception weights,
which are normally cached in PyTorch's hub checkpoints directory. Dataset
shards, VAE weights and Inception weights are not distributed in this folder.
COCO generation uses the VAE, tokenizer and text encoder subfolders of
`runwayml/stable-diffusion-v1-5` at the pinned revision documented in
[inference](INFERENCE.md). The trainer loads only the VAE. The local cached
components were tested; a fresh download/install remains unverified. Training
also accepts `--vae /path/to/local/model --local-files-only`.

W&B is optional and disabled by default. Enable it with `use_wandb=true` and
authenticate using `WANDB_API_KEY` or an existing login. Do not add an API key
to YAML or checkpoint arguments.
Console/code/Git/system metadata capture is disabled for opt-in runs; images
and captions require the separate `wandb.log_media=true` option.
