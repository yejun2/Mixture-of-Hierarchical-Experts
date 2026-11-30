# EMA checkpoints

The local release contains `celebahq_120000_ema.pt` and `coco_90000_ema.pt`.
Public download URLs are pending. Binaries are excluded from Git; distribute
them using release assets or a model host and publish their SHA256 manifests.

## CelebA-HQ

| Property | Value |
| --- | --- |
| SHA256 | `0c1d625b9267dbebdf3cb2fdc88f0f3f24354978dad7620480513b060e5bf717` |
| File bytes | 516,349,446 |
| EMA state entries | 810 |
| Stored training step | 120,000 |
| Historical FID | 7.991929054260254; fresh reevaluation reported separately |

The source checkpoint was named `0100000.pt`, but its stored step was 120,000.
All EMA tensors and dtypes were verified bitwise against that source. The
export contains only format version, EMA tensors, a whitelist of model and
transport/VAE settings, step, and provenance metadata. It omits optimizer,
duplicate model weights, service configuration and training-machine paths.
It loads with `torch.load(..., weights_only=True)`.

`celebahq_120000_ema.json` contains the export manifest. To export a trusted
legacy training checkpoint yourself:

```bash
python scripts/export_checkpoint.py --help
```

The EMA export is for inference. It does not contain the optimizer/model
states needed to resume the original training job.
The historical manifest's image counts are logged local counters; the
distributed-count caveat in [reproducibility](../docs/REPRODUCIBILITY.md)
also applies to CelebA. Fresh fixed-seed evaluations are recorded separately.

## COCO 2014

| Property | Value |
| --- | --- |
| File | `coco_90000_ema.pt` |
| SHA256 | `27639fa796cc15c9157793670f84875ffd1e1ef4cf8c5fdec8879b1b8b20aabb` |
| File bytes | 951,646,348 |
| EMA state entries | 934 |
| Stored training step | 90,000 |
| Historical FID | 20.004629135131836; historical count caveat applies |

All EMA tensors and dtypes match the recovered `0090000.pt` bitwise. The
source SHA256 is
`6eb2d19e099a7012696e0c8292902ed9957dbb0b3f580299b3d16af82c70904d`.
The export contains no optimizer state, W&B credentials or private machine
paths. It loads with `weights_only=True`. SD 1.5 VAE/text component references
are recorded in its inference metadata and `coco_90000_ema.json`.

The manifest's `historical_real_images` / `historical_fake_images` are logged
local counts, not deduplicated global counts. Read the
[historical aggregation audit](../docs/REPRODUCIBILITY.md) before interpreting
20.0046. The source checkpoint's older `best_fid` was saved before the 90k
on-the-fly evaluation. Neither public EMA export can resume the original
optimizer state.
