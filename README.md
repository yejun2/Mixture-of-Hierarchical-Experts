# Mixture-of-Hierarchical Experts (MoH)

Official PyTorch implementation of **Mixture-of-Hierarchical Experts: Optimized
Mamba Architecture for Vision Diffusion** (**NeurIPS 2026**).

[Yejun Jung](https://yejun2.github.io/) ·
[Dongyun Kim](https://pnu-viplab.github.io/team/member/?id=dongyun_kim_2026) ·
[Jinsun Park](https://pnu-viplab.github.io/team/)  
Pusan National University

[Project Page](https://yejun2.github.io/Mixture-of-Hierarchical-Experts/) |
[Paper](https://yejun2.github.io/Mixture-of-Hierarchical-Experts/assets/moh-paper.pdf) |
[arXiv](https://arxiv.org/abs/2612.01271) |
[Hugging Face](https://huggingface.co/yejuni/Mixture-of-Hierarchical-Experts) |
[Poster](https://yejun2.github.io/Mixture-of-Hierarchical-Experts/assets/moh-neurips-2026-poster.pdf) |
[Checkpoints](https://github.com/yejun2/Mixture-of-Hierarchical-Experts/releases/tag/v1.0.0)

MoH adapts Mamba-based diffusion to the changing spatial requirements of
denoising, from global structure to local details. It combines hierarchical
experts at 32×32, 16×16 and 8×8 latent resolutions with an Integrated Routing
Controller that coordinates active stages, spatial mixing/compression and
network depth at each denoising timestep.

## Performance and Weights

FID ↓ for 256×256 generation, as reported in the paper.

| Dataset | ZigMa | MoH-Base (ours) | Weights |
| --- | ---: | ---: | --- |
| CelebA-HQ | 14.27 | **7.99** | [Download](https://github.com/yejun2/Mixture-of-Hierarchical-Experts/releases/download/v1.0.0/moh_celebahq_ema.pt) |
| MS-COCO | 41.80 | **20.00** | [Download](https://github.com/yejun2/Mixture-of-Hierarchical-Experts/releases/download/v1.0.0/moh_coco_ema.pt) |

The authors also confirmed COCO FID **20.00** on an NVIDIA A100.

## Installation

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

Download checkpoints into `checkpoints/`:

```bash
mkdir -p checkpoints
curl -fL --retry 3 -o checkpoints/moh_celebahq_ema.pt \
  https://github.com/yejun2/Mixture-of-Hierarchical-Experts/releases/download/v1.0.0/moh_celebahq_ema.pt
curl -fL --retry 3 -o checkpoints/moh_coco_ema.pt \
  https://github.com/yejun2/Mixture-of-Hierarchical-Experts/releases/download/v1.0.0/moh_coco_ema.pt
```

Setup notes: [installation](docs/INSTALLATION.md) · [security](SECURITY.md).

## Training

Run from the repository root and replace `--data-root` with your local path:

```bash
# CelebA-HQ
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py \
  --config celebahq --data-root /path/to/celebahq-shards --gpus 4

# COCO
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py \
  --config coco --data-root /path/to/coco-shards --gpus 4
```

Training uses BF16 by default; W&B is disabled. Model/training settings are in
`config/celebahq.yaml` and `config/coco.yaml`.

## Evaluation

### Image generation

```bash
python scripts/sample.py --dataset celebahq --num-images 4 \
  --output-dir samples/celebahq
python scripts/sample.py --dataset coco --num-images 4 --batch-size 4 \
  --prompt "A red bus driving along a city street." --output-dir samples/coco
```

### Standard evaluation (FP32)

```bash
# CelebA-HQ
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  scripts/reproduce_celebahq.py --data-root /path/to/celebahq-shards \
  --amp fp32 --path baseline --batch-size 4 --seed 0 --allow-tf32 \
  --samples 4992 --real-samples 19968 --output-dir outputs/celebahq_fid_fp32

# COCO
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  scripts/reproduce_coco.py --data-root /path/to/coco-shards \
  --amp fp32 --path baseline --batch-size 4 --seed 0 --allow-tf32 \
  --samples 4992 --real-samples 19968 --output-dir outputs/coco_fid_fp32
```

### Accelerated evaluation (BF16 CUDA graphs)

Use a BF16-capable GPU and batch size one. For COCO,
`--caption-choice-batch-size 4` keeps caption selection aligned with the FP32 recipe.

```bash
# CelebA-HQ
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  scripts/reproduce_celebahq.py --data-root /path/to/celebahq-shards \
  --amp bf16 --path bf16-graphs --batch-size 1 --seed 0 --allow-tf32 \
  --samples 4992 --real-samples 19968 --output-dir outputs/celebahq_fid_bf16_graphs

# COCO
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  scripts/reproduce_coco.py --data-root /path/to/coco-shards \
  --amp bf16 --path bf16-graphs --batch-size 1 --caption-choice-batch-size 4 \
  --seed 0 --allow-tf32 --samples 4992 --real-samples 19968 \
  --output-dir outputs/coco_fid_bf16_graphs
```

Each evaluation saves images and `results.json` in its output directory.
More options: [inference](docs/INFERENCE.md) · [evaluation protocol](docs/REPRODUCIBILITY.md).

## Citation

```bibtex
@inproceedings{jungmixture,
  title     = {Mixture-of-Hierarchical Experts: Optimized Mamba Architecture for Vision Diffusion},
  author    = {Jung, Yejun and Kim, Dongyun and Park, Jinsun},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026}
}
```
