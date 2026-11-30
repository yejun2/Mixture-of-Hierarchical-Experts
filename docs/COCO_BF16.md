# COCO BF16 validation and timing

COCO has a native FP32/BF16 path and a batch-one BF16 CUDA graph path. The
checkpoint, shared model, transport, tolerances, and FP32 VAE are unchanged.
The graph runner retains the checkpoint's two local CMR routers, fixed-depth
encoder processors and fixed decoder. Routing is evaluated on every input.
It does not replace this architecture with the CelebA integrated controller.

## Fixed caption features

The strict validator and benchmark take a `.npy` array shaped
`[number_of_captions, 77, 768]`. Use actual stored features, keeping their
original dtype. To extract the first caption from eight distinct records:

```bash
python - /path/to/coco-shards/train-000000.tar /tmp/coco_captions.npy <<'PY'
import io, sys, tarfile
import numpy as np
captions = []
with tarfile.open(sys.argv[1]) as archive:
    for member in archive:
        if member.isfile() and member.name.endswith('.caption_feature.npy'):
            array = np.load(io.BytesIO(archive.extractfile(member).read()), allow_pickle=False)
            captions.append(array[0].copy())
            if len(captions) == 8:
                break
assert len(captions) == 8
np.save(sys.argv[2], np.stack(captions))
PY
```

The evaluation scripts consume the shards directly and do not need this file.
It is a small fixed input for exactness and standalone timing only.

## Same-process exactness

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/cuda_opt/validate_bf16_inference.py \
  --ckpt checkpoints/coco_90000_ema.pt \
  --caption-features /tmp/coco_captions.npy \
  --output-dir outputs/coco_graph_validation \
  --seeds 8 --timesteps 5 --sample-seeds 0,1,2,3 --trajectory-check \
  --allow-tf32 --vae /path/to/local/sd15/vae
```

Repeat without `--allow-tf32` in a fresh output directory for the default
sample CLI's TF32-disabled setting. The criterion is `torch.equal` without a
relaxed tolerance. The validator checks forward outputs and routes, all six
CMR branches, the decoder, caption changes and restoration with the same
input buffer, invalid caption rejection, output storage ownership, every
ODE call along the accelerated trajectory, final latents and decoded pixels.
The release's uint8 conversion is checked separately from the validator's
display image conversion. Both computations use BF16 autocast; this does not
assert BF16 equals FP32. The tested native kernel choices are shared within
one process; separate processes with cuDNN autotuning may differ numerically.

## Standalone timing

Run on an otherwise idle GPU, in separate fresh processes. The first command
measures the native BF16 reference; the second measures BF16 graphs:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_coco.py \
  --caption-features /tmp/coco_captions.npy --path baseline --amp bf16 \
  --warmup 30 --iters 100 --sampling-iters 4 --allow-tf32 \
  --vae /path/to/local/sd15 --local-files-only \
  --output results/coco_native_bf16_timing.json

CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_coco.py \
  --caption-features /tmp/coco_captions.npy --path bf16-graphs --amp bf16 \
  --warmup 30 --iters 100 --sampling-iters 4 --allow-tf32 \
  --vae /path/to/local/sd15 --local-files-only \
  --output results/coco_graph_bf16_timing.json
```

For the FP32 reference, use `--path baseline --amp fp32`. The benchmark fixes
batch size one. Forward timing uses seeded noise, timestep 0.5 and the first
caption. It reports both CUDA-event and wall-clock milliseconds, throughput
and peak denoiser memory. The generation timing includes adaptive ODE and
FP32 VAE decoding for four seeds/captions; its NFE counts are recorded.
Model loading, graph capture, prompt encoding, warmup, FID and file I/O are
excluded. Forward timing and memory are measured before loading the VAE.

Use `--path paired --amp bf16` with another output filename to compare native
BF16 and graphs in one process. Their timing order alternates, native kernel
choices are shared, and forward outputs, final latents, release pixels and
adaptive ODE call counts must agree exactly. This gives a speed comparison
with matching computations; memory includes both paths and graph buffers.
Separate-process timing records provide per-path denoiser memory. Independent
processes can select different native kernels and adaptive ODE call counts;
their generation-time ratio includes that variation.

For full 4,992-image native/graph evaluation commands and caption RNG grouping,
see [inference](INFERENCE.md). Full FID is a separate measurement from
same-process numerical agreement and from standalone speed benchmarks.
Measured release records are linked from [validation](VALIDATION.md).
