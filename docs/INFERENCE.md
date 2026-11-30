# CelebA BF16 and COCO text inference

The public CelebA sampler has two paths:

| Path | Denoiser | Intended use |
| --- | --- | --- |
| `--path baseline` | Original forward under BF16 autocast | Reference computation |
| `--path bf16-graphs` | Same operations captured in segmented CUDA graphs | Batch-one generation |

Both keep model weights in FP32 and use native BF16 autocast for supported
operations. Group normalization and activation behavior are retained. TF32 is
disabled. The VAE remains FP32. This does not mean every intermediate tensor
or operation executes in BF16.

The accelerated path captures the static prefix, encoder expert segments and
decoder routes separately. Routing remains dynamic between segments. It
preserves the original straight-through router arithmetic, including its
rounding behavior, and returns an owned output tensor so later graph replays
cannot overwrite ODE state. The native CUDA Mamba/convolution extensions
remain required.

The CelebA graph runner supports the supplied unconditional CelebA configuration,
CUDA, batch size one, fixed latent shape, and evaluation mode. It requires the
integrated controller, supported compression/depth routers, fixed selection
thresholds and no selection warmup. It rejects unsupported configurations.
COCO uses a separate text-conditioned runner described below.

```bash
python scripts/sample.py --num-images 16 --seed 0 --output-dir samples/graphs
python scripts/sample.py --path baseline --num-images 16 --seed 0 --output-dir samples/reference
```

Each image uses CPU noise seeded independently by `seed + image_index`.
`--save-latents` retains final latents beside the PNGs. `sampling.json` records
the chosen precision, solver, checkpoint and VAE. The command refuses to
overwrite existing seed images/latents.

For an offline VAE, pass `--vae /path/to/sd-vae-ft-ema --local-files-only`.
To check exactness, run the validator documented in the root README. It checks
the same-process original/accelerated paths with `torch.equal`, all expert
branches, dynamic routes and optional ODE trajectories/pixels. Exactness is
established for the tested stack; different GPU libraries or execution
settings can select different native kernels.

Benchmark only after graph capture and warmup. The historical paper table's
FP16 measurements are separate from the current BF16 results; do not relabel
them. Refer to [validation](VALIDATION.md) for the measured release results.


## COCO prompts and EMA evaluation

```bash
python scripts/sample.py --dataset coco \
  --prompt "A red bus driving along a city street." \
  --num-images 4 --batch-size 4 --save-latents --output-dir samples/coco
```

Use repeated `--prompt` arguments, a JSON list in `--prompts-file`, or a text
file with one caption per line. Captions cycle when fewer are supplied than
requested images. The tokenizer pads/truncates to 77 tokens; the SD 1.5 CLIP
last hidden state conditions the model without classifier-free guidance.
The COCO EMA and native FP32 denoiser are selected automatically. Explicit
`--amp bf16` is supported but its FID must be measured separately from FP32.
The prompt encoder is FP32; fixed-shard evaluation instead uses the stored
features (which were extracted with FP16 encoders), avoiding re-encoding.

Pass `--vae /path/to/local/sd15 --text-model /path/to/local/sd15
--local-files-only` for offline generation. A direct VAE directory is also
accepted by `--vae`; the text-model directory needs `tokenizer/` and
`text_encoder/` subfolders. Defaults pin SD 1.5 revision
`451f4fe16113bff5a5d2269ed5ad43b0592e9a14`. Generated metadata records the
model references, precision, checkpoint SHA256, captions, seeds and solver.

For fixed-shard FID on GPUs 0–3:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  scripts/reproduce_coco.py --data-root /path/to/coco-shards \
  --output-dir outputs/coco_fid --allow-tf32 \
  --vae /path/to/local/sd15 --local-files-only
```

Defaults are 4,992 generated images, 19,968 real images, four generated
images per GPU per batch, seed zero and FP32 denoising. This evaluates the
corrected and historical-style aggregation profiles described in
[reproducibility](REPRODUCIBILITY.md). Output contains images, per-rank input
records, progress, sufficient FID statistics and `results.json`. Use a fresh
output directory. `--amp bf16` enables a separate native BF16 evaluation. To
select the COCO graph runner, use `--amp bf16 --path bf16-graphs --batch-size 1`.

### COCO BF16 graphs

```bash
python scripts/sample.py --dataset coco --path bf16-graphs --amp bf16 \
  --batch-size 1 --prompt "A red bus driving along a city street." \
  --num-images 4 --save-latents --output-dir samples/coco_graphs
```

The supplied COCO checkpoint has fixed-depth Mamba processors, two local
compression routers, and a fixed decoder. It does not have the integrated
controller or dynamic depth/decoder routing of the CelebA checkpoint. Its
dedicated `BF16COCOBatch1Inference` runner captures the prefix, three branches
of each compression segment, and the decoder. Each compression branch is
selected from the current input. Both projected encoder text and raw decoder
text are updated from the supplied caption on every call. All inputs must
retain their capture shape, dtype and device; every call requires `y`.

This path keeps FP32 weights, native BF16 autocast, native normalization and
activation operations, and FP32 VAE decoding. It requires batch one and the
supplied architecture. It rejects unsupported controllers, auxiliary adapters
and unconditional configurations. COCO defaults remain native FP32;
request the graph path explicitly. In the sample CLI, `--path bf16-graphs`
with automatic precision selects BF16.

For an evaluation with the same captions as the native batch-four recipe:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  scripts/reproduce_coco.py --data-root /path/to/coco-shards \
  --output-dir outputs/coco_bf16_graphs --amp bf16 --path bf16-graphs \
  --batch-size 1 --caption-choice-batch-size 4 --allow-tf32 \
  --vae /path/to/local/sd15 --local-files-only
```

`--caption-choice-batch-size` controls only caption RNG grouping. Its default
is the denoiser batch size. Set it to four when comparing a batch-one graph
run to the existing four-GPU batch-four reference, so captions and per-image
noise seeds match. Denoiser and VAE batch sizes still differ. A graph/native
exactness comparison must use the same batch size and execution settings.

See [COCO validation and benchmark commands](COCO_BF16.md) for preparing fixed
caption inputs, comparing all branches/ODE outputs/pixels, and measuring
denoiser latency separately from ODE plus VAE generation time.


## CelebA FID with the public BF16 graph path

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  scripts/reproduce_celebahq.py --data-root /path/to/celebahq-shards \
  --output-dir outputs/celebahq_fid --amp bf16 --path bf16-graphs --batch-size 1 --allow-tf32 \
  --vae /path/to/local/sd-vae-ft-ema --local-files-only
```

This reconstructs real images from the unscaled stored VAE latents, then
compares them with 4,992 BF16 graph generations. It records the same three
aggregation profiles as the COCO evaluator. The historical 7.9919 evaluator
used the raw FP32 EMA; a BF16 measurement is a separate result. To evaluate
the historical precision profile, select `--amp fp32 --path baseline
--batch-size 4 --allow-tf32`. Neither command replays the missing historical
training RNG state. The BF16 native baseline is available with `--amp bf16
--path baseline`.


The CelebA reevaluation recipe above explicitly allows TF32 for eligible
FP32 operations, including VAE decoding; denoiser autocast remains BF16.
Use the same `--allow-tf32` setting in `scripts/sample.py` to match that
recipe. The default sample CLI keeps TF32 disabled. Both TF32 settings have
separate same-process BF16 native/graph equivalence checks. Record TF32 as
well as denoiser precision when comparing evaluations.
