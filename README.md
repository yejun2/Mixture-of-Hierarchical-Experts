# Mixture-of-Hierarchical Experts (MoH)

**Mixture-of-Hierarchical Experts: Optimized Mamba Architecture for Vision Diffusion**  
Yejun Jung, Dongyun Kim, Jinsun Park · NeurIPS 2026

[Paper](https://github.com/yejun2/Mixture-of-Hierarchical-Experts/blob/main/paper.pdf)

## Overview

Diffusion denoising needs different spatial information over time: early steps
establish the overall image structure, while later steps refine local details.
MoH adapts a Mamba-based diffusion backbone to these changing requirements.

The architecture organizes Mamba experts at 32×32, 16×16 and 8×8 latent
resolutions. An Integrated Routing Controller (IRC) selects active resolutions,
spatial mixing before downsampling and the number of Mamba blocks at each
denoising timestep. This combines hierarchical spatial processing with adaptive
computation.

This repository supports unconditional CelebA-HQ 256 generation and
text-conditioned COCO 2014 generation. Both tasks use a shared model and
training implementation, with dataset-specific configurations, EMA evaluation
and optional BF16 CUDA graph inference.

[Performance and weights](#performance-and-model-weights) ·
[Environment setup](#environment-setup) · [Training](#training) ·
[Evaluation](#evaluation)

## Performance and Model Weights

The following FID scores are reported in the paper for 256×256 generation.
Lower is better.

| Dataset | ZigMa FID ↓ | MoH-Base (ours) FID ↓ | Our model weights |
| --- | ---: | ---: | --- |
| CelebA-HQ | 14.27 | **7.99** | [Download](https://github.com/yejun2/Mixture-of-Hierarchical-Experts/releases/download/v1.0.0/moh_celebahq_ema.pt) |
| MS-COCO | 41.80 | **20.00** | [Download](https://github.com/yejun2/Mixture-of-Hierarchical-Experts/releases/download/v1.0.0/moh_coco_ema.pt) |

Download the verified EMA exports from the [v1.0.0 release](https://github.com/yejun2/Mixture-of-Hierarchical-Experts/releases/tag/v1.0.0).
Checkpoint binaries are excluded from Git and are not included in a clone.
Place the selected EMA export in `checkpoints/`:

| Dataset | Checkpoint path |
| --- | --- |
| CelebA-HQ 256 | `checkpoints/moh_celebahq_ema.pt` |
| COCO 2014 | `checkpoints/moh_coco_ema.pt` |

```bash
mkdir -p checkpoints
curl -fL --retry 3 -o checkpoints/moh_celebahq_ema.pt \
  https://github.com/yejun2/Mixture-of-Hierarchical-Experts/releases/download/v1.0.0/moh_celebahq_ema.pt
curl -fL --retry 3 -o checkpoints/moh_coco_ema.pt \
  https://github.com/yejun2/Mixture-of-Hierarchical-Experts/releases/download/v1.0.0/moh_coco_ema.pt
```

The repository includes JSON manifests and `checkpoints/SHA256SUMS` with expected
SHA256 hashes.
Each sampler needs only its dataset's checkpoint. The exports preserve the
original EMA tensors and dtypes, without credentials or optimizer state.
They support generation/evaluation; resuming training requires a full training
checkpoint. See [checkpoint details](checkpoints/README.md).

Paper scores and fresh fixed-seed measurements are listed separately in
[Evaluation](#interpret-the-results). Historical RNG states and complete input
lists were not saved; see the [reproduction protocol](docs/REPRODUCIBILITY.md).

## Environment Setup

Use Linux and a CUDA-capable NVIDIA GPU with BF16 support for the accelerated
path. Local validation used Python 3.11, PyTorch 2.4.1+cu124, CUDA 12.4,
Triton 3.0.0 and RTX A6000 GPUs. Native extensions require a compatible CUDA
toolkit and C++ compiler; `environment.yml` specifies GCC/G++ 11.

```bash
git clone https://github.com/yejun2/Mixture-of-Hierarchical-Experts.git
cd Mixture-of-Hierarchical-Experts

conda env create -f environment.yml
conda activate moh
export CUDA_HOME="$CONDA_PREFIX"

CAUSAL_CONV1D_FORCE_BUILD=TRUE python -m pip install --no-build-isolation -e ./dis_causal_conv1d
MAMBA_FORCE_BUILD=TRUE python -m pip install --no-build-isolation -e ./dis_mamba

python tests/check_release.py
```

Run subsequent commands from the repository root with this environment active.
Build the included native sources: MoH requires their local changes.
The pinned runtime has known dependency advisories; read [SECURITY.md](SECURITY.md).
Fresh environment installation and native extension builds remain unverified.
See [installation details](docs/INSTALLATION.md).

After downloading **both** model weights, verify checksums, checkpoint schemas
and strict model loading:

```bash
python tests/check_release.py --check-weights
python tests/check_models.py
```

Auxiliary models are loaded at pinned revisions: CelebA uses
`stabilityai/sd-vae-ft-ema`; COCO uses the VAE, tokenizer and CLIP text encoder
from `runwayml/stable-diffusion-v1-5`. Prepare a model cache or local copies,
or allow a download on first use. Tested local components and revision IDs
are documented in [inference](docs/INFERENCE.md); fresh downloads remain unverified.

## Training

### Prepare data

Training and dataset-based FID evaluation require prepared shards. Images,
captions and latent shards are obtained separately. Follow [data preparation and shard formats](docs/DATA.md):

- **CelebA-HQ:** provide the documented latent WebDataset shards. Real reference
  images are reconstructed from stored, unscaled VAE latents.
- **COCO 2014:** obtain raw training/validation images and caption annotations,
  then prepare shards with the supplied script:

```bash
python scripts/prepare_coco.py --raw-dir /path/to/coco2014 \
  --output-dir data/coco --seed 0
python scripts/check_coco_shard.py data/coco/train-000000.tar
```

COCO preprocessing uses pinned SD 1.5 components, defaults to FP16 encoding,
and stores float32 arrays. Newly sampled VAE latents need not match historical
shards byte for byte. FID also needs cached or downloaded torch-fidelity
Inception weights.

### Launch training

CelebA-HQ and COCO share
`model_hierarchy_hybrid.HierarchicalMambaHybrid`, with dataset-specific routing
settings. Select a dataset configuration
and prepared shards through the common launcher:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py \
  --config celebahq --data-root /path/to/celebahq-shards --gpus 4

CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py \
  --config coco --data-root /path/to/coco-shards --gpus 4
```

Training starts from initialization by default and uses BF16; `--precision no`
selects FP32. Historical batch sizes are recorded in the supplied configs.
Adjust them for your hardware and experiments with Hydra overrides, for example
`data.batch_size=8 data.sample_fid_bs=1`. Changing batch size changes the training
protocol. Add `--dry-run` to inspect the command. Local VAE loading accepts
`--vae /path/to/local/model --local-files-only`.

Resuming a new job requires its full training checkpoint, including optimizer
state; the released EMA exports are for inference/evaluation. Full training
from initialization has not been rerun; local checks cover short training runs.

W&B is disabled by default. Authenticate with `WANDB_API_KEY` or an existing
login, then append `use_wandb=true wandb.entity=YOUR_ENTITY` to enable metrics.
Images and captions additionally require `wandb.log_media=true`. Keep actual
credentials out of commands and configuration.

Both dataset configurations are in `config/`; the shared model is in
`model_hierarchy_hybrid.py`, with helpers in `model_hierarchy_only.py` and
`model_zigma.py`. Optional accelerated inference runners are in `moh_cuda/`.

## Evaluation

### Generate images

These examples require the selected EMA and auxiliary models, without dataset
images or latent shards.

#### CelebA-HQ: BF16 accelerated generation

```bash
python scripts/sample.py --dataset celebahq \
  --ckpt checkpoints/moh_celebahq_ema.pt \
  --path bf16-graphs --amp bf16 --batch-size 1 \
  --num-images 4 --seed 0 --output-dir samples/celebahq_bf16_graphs
```

#### COCO: FP32 reference generation

```bash
python scripts/sample.py --dataset coco \
  --ckpt checkpoints/moh_coco_ema.pt \
  --prompt "A red bus driving along a city street." \
  --path baseline --amp fp32 --batch-size 4 \
  --num-images 4 --seed 0 --output-dir samples/coco_fp32
```

#### COCO: BF16 accelerated generation

```bash
python scripts/sample.py --dataset coco \
  --ckpt checkpoints/moh_coco_ema.pt \
  --prompt "A red bus driving along a city street." \
  --path bf16-graphs --amp bf16 --batch-size 1 \
  --num-images 4 --seed 0 --output-dir samples/coco_bf16_graphs
```

Both datasets also support native BF16 with `--path baseline --amp bf16`.
CUDA graph inference requires BF16 and batch size one. Weights and VAE decoding
remain FP32; supported denoiser operations use BF16 autocast.

Outputs are seed-named PNG files and `sampling.json` recording precision,
solver and generation settings. Use a fresh output directory for each run;
existing seed images are not overwritten. Add `--save-latents` for final
latents. For multiple COCO prompts, repeat `--prompt` or provide
`--prompts-file prompts.txt` with one caption per line.

For offline CelebA generation, append `--vae /path/to/sd-vae-ft-ema
--local-files-only`. For offline COCO generation, append
`--vae /path/to/sd15 --text-model /path/to/sd15 --local-files-only`; the SD 1.5
root must contain `vae/`, `tokenizer/` and `text_encoder/`.

The generation examples keep TF32 disabled. FID recipes below allow
TF32 for eligible FP32 operations; record precision, batching and TF32 when
comparing outputs. See [inference options](docs/INFERENCE.md).

### Run fixed-seed FID evaluation

These recipes use four GPUs, 4,992 unique generated images and 19,968 real
reference images. Replace shard paths with your own directories.

**CelebA-HQ, BF16 graphs:**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  scripts/reproduce_celebahq.py --data-root /path/to/celebahq-shards \
  --ckpt checkpoints/moh_celebahq_ema.pt \
  --amp bf16 --path bf16-graphs --batch-size 1 \
  --samples 4992 --real-samples 19968 --seed 0 --allow-tf32 \
  --output-dir outputs/celebahq_fid_bf16_graphs
```

**COCO, FP32 reference:**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  scripts/reproduce_coco.py --data-root /path/to/coco-shards \
  --ckpt checkpoints/moh_coco_ema.pt \
  --amp fp32 --path baseline --batch-size 4 \
  --samples 4992 --real-samples 19968 --seed 0 --allow-tf32 \
  --output-dir outputs/coco_fid_fp32
```

**COCO, BF16 graphs with matching caption selection:**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  scripts/reproduce_coco.py --data-root /path/to/coco-shards \
  --ckpt checkpoints/moh_coco_ema.pt \
  --amp bf16 --path bf16-graphs --batch-size 1 --caption-choice-batch-size 4 \
  --samples 4992 --real-samples 19968 --seed 0 --allow-tf32 \
  --output-dir outputs/coco_fid_bf16_graphs
```

Caption grouping of four preserves the caption selection used by the COCO
batch-four reference; denoiser and VAE batching still differ. For offline
evaluation, append `--vae /path/to/local/model --local-files-only` using a
CelebA VAE directory or COCO SD 1.5 root. Stored COCO text features are used
directly, so evaluation does not need to run the text encoder.

### Interpret the results

Each run saves `results.json`, generated images, input/seed records and FID
sufficient statistics. It reports three labeled comparisons:

| Result field | Real observations | Fake observations |
| --- | --- | --- |
| `fid_more_real` | 19,968 | 4,992 unique generations |
| `fid_balanced` | 4,992 | 4,992 unique generations |
| `fid_legacy_duplicate_fake` | 19,968 | Fourfold repetition of the same 4,992 generations |

The last field emulates historical distributed aggregation. Compare the same
field and reference construction. Completed local measurements are:

| Dataset / denoiser | Historical recorded FID | Fresh `fid_more_real` |
| --- | --- | --- |
| CelebA-HQ / BF16 graphs | 7.9919, historical FP32 EMA | 7.9980 |
| COCO / FP32 reference | 20.0046 | 20.6572 |
| COCO / BF16 graphs | — | 20.6653 |

These fresh measurements use fixed input selection and seeds. Historical RNG
states and complete input lists were not saved, and the runtime differs from
the historical COCO environment. Full protocol and precision/count comparisons
are in [reproducibility](docs/REPRODUCIBILITY.md) and
[validation results](docs/VALIDATION.md).

For existing real/fake image directories, see
`python scripts/evaluate_fid.py --help`. That tool reads RGB uint8 images
without resizing/cropping; reference image construction affects FID.

### Validate accelerated inference

To check native versus accelerated CelebA BF16 inference:

```bash
python scripts/cuda_opt/validate_bf16_inference.py \
  --ckpt checkpoints/moh_celebahq_ema.pt --output-dir outputs/validation \
  --seeds 16 --timesteps 9 --sample-seeds 0,1,2,3 --trajectory-check \
  --vae /path/to/local/sd-vae-ft-ema
```

This compares outputs, routes, final latents and decoded pixels with
`torch.equal` in one process at matching precision. Independent processes
with cuDNN autotuning can choose different kernels. FP32/BF16 identity is not
asserted. For COCO exactness checks and paired timing commands, see
[COCO BF16 validation and benchmarks](docs/COCO_BF16.md).

Additional details: [installation](docs/INSTALLATION.md),
[data](docs/DATA.md), [inference](docs/INFERENCE.md),
[validation](docs/VALIDATION.md) and [release scope](docs/RELEASE_SCOPE.md).

## Acknowledgment

## Citation
