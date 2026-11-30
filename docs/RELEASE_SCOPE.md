# Release scope

This directory is an independent release copy. The research checkout and the
earlier staging directory are retained separately and are not release inputs
that should be published wholesale.

The supported configurations are CelebA-HQ 256 unconditional generation and
COCO 2014 text-conditioned generation. CelebA ablations, alternate
decoder model families, submission/rebuttal launchers, experiment logs, dataset
shards and private Git history are excluded.

## Model curation

`model_hierarchy_hybrid.py` was reduced from 18,026 to 12,748 lines by removing
26 unreachable top-level definitions. `model_hierarchy_only.py` was reduced
from 1,332 to 126 lines, retaining the four helpers imported by the main model.
Every retained function/class has the same Python AST as its source version.
`model_zigma.py` and the BF16 runtime were copied without computational changes.

This is a conservative compatibility release. The main model still contains
internal routing options and constructor arguments used by the research code.
Those options are retained because removing them would require a separate
model rewrite and broader training validation. Only the two supplied model
configurations are release targets.

## Public entry points

- `scripts/train.py`: explicit configuration, shard root and GPU count.
- `scripts/sample.py`: CelebA BF16/graph generation and COCO prompt generation.
- `scripts/reproduce_coco.py`: distributed fixed-seed COCO EMA FID evaluation.
- `scripts/reproduce_celebahq.py`: EMA FID using decoded real latents.
- `scripts/prepare_coco.py`: COCO latent/text shard preparation.
- `scripts/check_coco_shard.py`: validation of the COCO shard schema.
- `scripts/evaluate_fid.py`: FID on explicit real/fake image directories.
- `scripts/benchmark_inference_latency.py`: inference timing and memory.
- `scripts/benchmark_coco.py`: COCO denoiser and ODE plus VAE timing with stored captions.
- `scripts/cuda_opt/validate_bf16_inference.py`: strict inference comparisons.
- `scripts/export_checkpoint.py`: whitelist-based EMA export from a trusted
  legacy training checkpoint.

The training wrapper now composes configuration without private W&B files,
uses environment-based W&B authentication, honors `allow_tf32`, saves plain
configuration dictionaries, initializes EMA after DDP model synchronization,
and enables only FID by default. The model,
transport loss, AdamW and EMA computations are preserved.
Image-free latent loading omits the image rename, W&B-disabled logging works
without run metadata, and sampling errors propagate instead of substituting
random noise during evaluation.

## Publication status

The local directory includes both CelebA and recovered COCO EMA exports.
Weight files are ignored by Git and need separate release/model-host download
URLs. The original COCO backup remains separate and untouched; raw Hydra files
and training checkpoints are not public inputs because they contain service
configuration. Only whitelisted inference settings and EMA tensors are exported.
The common model and CelebA BF16 runtime were not changed by COCO integration.
COCO BF16 acceleration was added separately in `moh_cuda/coco_bf16_inference.py`,
retaining its local compression routers and fixed decoder.
See the count audit in [reproducibility](REPRODUCIBILITY.md) for historical FID
aggregation and the corrected public training behavior.

Before publishing, fill in the checkpoint download URL and final paper
bibliography in `CITATION.cff`. This directory has no inherited private Git
history. See [validation](VALIDATION.md) for what has actually been tested.
