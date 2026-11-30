# Reproducibility and experiment provenance

Historical results and fresh fixed-seed evaluations are recorded separately.

| Item | CelebA-HQ 256 | COCO 2014 |
| --- | --- | --- |
| Historical FID | 7.991929054260254 | 20.004629135131836 |
| Recorded step | 120,000 | 90,000 |
| Logged real / fake count | 4,992 / 4,992 | 4,992 / 4,992; see count audit below |
| Parameters | 129,017,751 | 237,832,653 |
| Run ID | `w8qcv5l0` | `azji11no` |
| Checkpoint | Exported EMA available | Recovered 90k EMA available |
| Source status | Curated source and strict EMA load | Recovered model/configuration compared against common release model |

The CelebA source checkpoint filename suggested 100k steps, but its stored
`train_steps` is 120,000. All 810 EMA state entries and dtypes are preserved
bitwise. COCO has 934 EMA entries, also preserved bitwise. The COCO source
checkpoint stores `best_fid=21.5207901` from the previous evaluation: the
trainer saved the 90k checkpoint before evaluating that same step at 20.0046.
See the [checkpoint manifests](../checkpoints/README.md).

The private COCO backup contains the model, trainer and Hydra settings.
The release uses one shared model rather than replacing it with the older
snapshot. Under shared current dependencies, recovered and release models
strictly load the EMA and agree bitwise in all 48 tested FP32/BF16 forward
cases, covering TF32 on/off, batch sizes 1/2, two seeds and three time points.
This is computational compatibility evidence, not a claim that all historical
source files or the historical software environment are identical.

## Common sampling details

Both configurations consume 4-channel, 32x32 latents for 256x256 images and
use linear velocity transport, Dopri5 (`atol=1e-6`, `rtol=1e-3`), no
classifier-free guidance, and FP32 VAE decoding. The recorded ODE configuration
and public sampling tools use 250 output time points. The historical trainer
called `sample_ode()` without arguments, using its default of 50 output
points. These are interpolated output times, not a fixed denoiser-call count.
On the current stack, 50 versus 250 gave identical denoiser times/outputs
and final latents in the tested COCO FP32 and CelebA BF16 graph cases; see
[the output-grid check](../results/ode_output_grid_equivalence.json). Generated
latents are divided by 0.18215 before decoding. Adaptive denoiser-call counts
are not fixed by the number of output time points. Integer conversion is
`clamp(127.5 * decoded + 128, 0, 255).byte()`.

CelebA uses `stabilityai/sd-vae-ft-ema`. Its historical real-image path decodes
precomputed, unscaled latents when `data.latent_only=true`; this differs from
using the original JPEGs as the reference distribution.

COCO uses the SD 1.5 VAE and CLIP tokenizer/text encoder. Its real images are
RGB images stored in the training shards, with one stored caption feature
selected per batch. The historical on-the-fly evaluator invokes the raw EMA
without autocast, hence the default COCO reevaluation denoiser is FP32.
The old trainer globally enabled TF32 despite its YAML value; pass
`--allow-tf32` for the historical-style reevaluation. New public training
honors its explicit `allow_tf32` configuration and defaults to BF16 training.
Training precision and raw-EMA evaluation precision are separate settings.

## Historical distributed count audit

On four ranks, the recovered trainer reads `5000 // 64 = 78` real batches
**per rank**: 4,992 local real images, summed by Torchmetrics into 19,968
real observations. For fakes it generates `5000 // (4 * 4) = 312` batches of
four per rank, giving 4,992 unique images globally. It manually gathers each
batch onto every rank before updating a synchronized metric. Each rank thus
accumulates all 4,992 fakes, and metric synchronization counts those fakes
four times: 19,968 effective observations. The logged 4,992/4,992 values are
local counters read after metric synchronization restores local state.
Repeated fake observations also change the unbiased covariance denominator.
The historical 20.0046 result must therefore retain this protocol caveat.
CelebA also used four ranks with the same gathered-fake/synchronized-metric
structure. Its real batches were size 16 (`5000 // 16 = 312`), also giving
4,992 local and 19,968 effective real observations. The same count caveat
applies to its historical 7.9919 record.

`scripts/reproduce_coco.py` and `scripts/reproduce_celebahq.py` generate each
fake once and save sufficient statistics for three labeled comparisons:

| Result field | Real observations | Fake observations | Unique generated images |
| --- | --- | --- | --- |
| `fid_balanced` | 4,992 | 4,992 | 4,992 |
| `fid_more_real` | 19,968 | 4,992 | 4,992 |
| `fid_legacy_duplicate_fake` | 19,968 | 19,968 with fourfold repetition | 4,992 |

These count values describe the default four-GPU invocation. The last profile
emulates the recovered aggregation arithmetic, not its exact input images or
training RNG sequence. Real inputs use a deterministic prefix of sorted
training shards. CelebA real images are decoded from stored latents; COCO
uses stored images and caption features. CPU noise is seeded independently
per image. Training RNG state and evaluation image lists were not saved.
`inputs_rank*.json` records COCO keys, captions and seeds;
`real_inputs_rank*.json` records CelebA reference keys, and
`fid_stats.pt` permits recalculation without regenerating images.

New public training updates FID with local fake images, synchronizes once,
and matches the global real count to the actual generated count. It reports
global counts explicitly. This correction is separate from historical data.

The original COCO run recorded PyTorch 2.7.1/CUDA 12.8; local release validation
uses PyTorch 2.4.1/CUDA 12.4. Matching a historical score requires matching
input selection, VAE, precision, solver, counts and runtime. Full training
from random initialization and a fresh environment rebuild remain unverified.


## Distributed EMA initialization

The recovered trainer creates EMA before DDP broadcasts model parameters,
while setting device-specific random seeds. The public trainer initializes
EMA from the synchronized model after `accelerator.prepare()`. Four-GPU
training verified four distinct pre-DDP initializations and identical EMA
state hashes after both tested optimizer steps. Resume loading occurs after
this initialization and replaces EMA with the checkpoint state. Exported
historical EMA tensors are unchanged by this training-only correction.
