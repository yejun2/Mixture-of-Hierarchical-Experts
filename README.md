# Mixture-of-Hierarchical Experts (MoH)

**Mixture-of-Hierarchical Experts: Optimized Mamba Architecture for Vision Diffusion**  
Yejun Jung, Dongyun Kim, Jinsun Park · NeurIPS 2026

[Paper](https://github.com/yejun2/Mixture-of-Hierarchical-Experts/blob/main/paper.pdf)

## Overview

MoH is a Mamba-based vision diffusion architecture with hierarchical experts
and timestep-aware routing. This repository supports unconditional CelebA-HQ
and text-conditioned MS-COCO generation at 256×256 resolution.

## Performance and Weights

FID ↓ at 256×256, as reported in the paper.

| Dataset | ZigMa | MoH-Base (ours) | Weights |
| --- | ---: | ---: | --- |
| CelebA-HQ | 14.27 | **7.99** | [Download](https://github.com/yejun2/Mixture-of-Hierarchical-Experts/releases/download/v1.0.0/moh_celebahq_ema.pt) |
| MS-COCO | 41.80 | **20.00** | [Download](https://github.com/yejun2/Mixture-of-Hierarchical-Experts/releases/download/v1.0.0/moh_coco_ema.pt) |

The authors also confirmed COCO FID **20.00** on an NVIDIA A100.

## Environment Setup

Linux, Python 3.11, CUDA 12.4, PyTorch 2.4.1 and Triton 3.0.0.

```bash
git clone https://github.com/yejun2/Mixture-of-Hierarchical-Experts.git
cd Mixture-of-Hierarchical-Experts
conda env create -f environment.yml
conda activate moh
export CUDA_HOME="$CONDA_PREFIX"
CAUSAL_CONV1D_FORCE_BUILD=TRUE python -m pip install --no-build-isolation -e ./dis_causal_conv1d
MAMBA_FORCE_BUILD=TRUE python -m pip install --no-build-isolation -e ./dis_mamba
```

Download both EMA checkpoints into `checkpoints/` and verify them:

```bash
mkdir -p checkpoints
curl -fL --retry 3 -o checkpoints/moh_celebahq_ema.pt \
  https://github.com/yejun2/Mixture-of-Hierarchical-Experts/releases/download/v1.0.0/moh_celebahq_ema.pt
curl -fL --retry 3 -o checkpoints/moh_coco_ema.pt \
  https://github.com/yejun2/Mixture-of-Hierarchical-Experts/releases/download/v1.0.0/moh_coco_ema.pt
python tests/check_release.py --check-weights
python tests/check_models.py
```

Auxiliary VAE/CLIP models and offline setup: [installation](docs/INSTALLATION.md)
and [inference](docs/INFERENCE.md). Dependency notices: [SECURITY.md](SECURITY.md).

## Training

Prepare CelebA-HQ or COCO latent WebDataset shards following [the data guide](docs/DATA.md).
For COCO 2014 images and caption annotations:

```bash
python scripts/prepare_coco.py --raw-dir /path/to/coco2014 \
  --output-dir data/coco --seed 0
```

Train on four GPUs, replacing the shard paths:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py \
  --config celebahq --data-root /path/to/celebahq-shards --gpus 4
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py \
  --config coco --data-root /path/to/coco-shards --gpus 4
```

Training uses BF16 by default; W&B is disabled. Dataset/model settings are in
`config/celebahq.yaml` and `config/coco.yaml`.

## Evaluation

Generate images with the downloaded checkpoints:

```bash
python scripts/sample.py --dataset celebahq --num-images 4 \
  --output-dir samples/celebahq
python scripts/sample.py --dataset coco --num-images 4 --batch-size 4 \
  --prompt "A red bus driving along a city street." --output-dir samples/coco
```

Run FP32 FID evaluation on four GPUs:

```bash
# CelebA-HQ
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  scripts/reproduce_celebahq.py --data-root /path/to/celebahq-shards \
  --amp fp32 --path baseline --batch-size 4 --seed 0 --allow-tf32 \
  --samples 4992 --real-samples 19968 --output-dir outputs/celebahq_fid

# COCO
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  scripts/reproduce_coco.py --data-root /path/to/coco-shards \
  --amp fp32 --path baseline --batch-size 4 --seed 0 --allow-tf32 \
  --samples 4992 --real-samples 19968 --output-dir outputs/coco_fid
```

Scores are saved in each output directory's `results.json`.
For accelerated BF16, use `--amp bf16 --path bf16-graphs --batch-size 1`;
COCO FID additionally uses `--caption-choice-batch-size 4`.
See [inference options](docs/INFERENCE.md) and [evaluation protocol](docs/REPRODUCIBILITY.md).

## Citation

```bibtex
@inproceedings{jungmixture,
  title     = {Mixture-of-Hierarchical Experts: Optimized Mamba Architecture for Vision Diffusion},
  author    = {Jung, Yejun and Kim, Dongyun and Park, Jinsun},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026}
}
```
