# WebDataset input

The release does not redistribute dataset images, captions or latent shards.
Point `scripts/train.py --data-root` at shards prepared for the selected
configuration. Hydra overrides can change shard patterns and batch sizes.

## CelebA-HQ 256

The recorded configuration expects `train-000000.tar` through
`train-000029.tar`. Each sample uses a shared filename prefix, for example
`000000.latent.npy`, and the following fields:

| Field | Shape/type | Meaning |
| --- | --- | --- |
| `latent.npy` | float32 `[4,32,32]` | VAE latent before multiplying by 0.18215 |
| `image.png` | RGB 256x256 | Image field when image-based loading is enabled |

With the supplied `data.latent_only=true`, neither the training nor real-image
loader needs PNGs. The diffusion trainer applies the 0.18215 scale and the FID
real-image path decodes unscaled latents through the VAE. Retain the original
latent extraction/preprocessing protocol to compare historical scores.
The recorded configuration uses the training shard range for both declared
train/validation fields; do not assume it denotes a held-out split.

## COCO 2014

The recorded shard patterns are `train-{000000..000082}.tar` and
`val-{000000..000040}.tar`. Fields are renamed by `config/coco.yaml`:

| Loader key | Meaning |
| --- | --- |
| `image` | RGB image used by the real-image metric path |
| `img_feature` | Precomputed unscaled VAE latent `[4,32,32]` |
| `caption_feature` | Caption embeddings `[N,T,768]` |
| `caption` | The corresponding N caption strings |

The trainer selects one caption index per batch and scales image latents by
0.18215. Use the exact physical field suffixes in `config/coco.yaml`.
The recovered checkpoint and the shard-preparation algorithm are available.
The preparation script follows the local COCO preprocessor used to build the
available shards; the original shard manifest did not record its RNG seed.
Newly extracted stochastic VAE latents are not asserted to be byte-identical
to historical latents.

### Prepare COCO shards

Obtain COCO 2014 `train2014/`, `val2014/` and the caption annotation JSONs
under one raw directory. The script can extract existing local ZIPs with
`--extract-zips`; it does not download the dataset.

```bash
python scripts/prepare_coco.py --raw-dir /path/to/coco2014 \
  --output-dir data/coco --seed 0
python scripts/check_coco_shard.py data/coco/train-000000.tar
```

Preparation center-crops/resizes images to 256, stores RGB JPEGs and samples
unscaled SD 1.5 VAE posteriors. It stores five captions and their 77x768 CLIP
features per image. Encoder computation defaults to FP16; arrays are saved
as float32. The SD 1.5 revision is pinned to
`451f4fe16113bff5a5d2269ed5ad43b0592e9a14`. `manifest.json` records the seed,
revision and encoding dtype. For an offline model, pass
`--model-id /path/to/local/sd15 --local-files-only`.

Default 1,000-sample shards yield 83 training shards (82,783 images) and
41 validation shards (40,504 images). Both public training-time FID and the
COCO reevaluation use training images. The reevaluation selects a fixed
prefix; the historical trainer used repeated rank/worker streams. Neither is
a held-out caption-quality benchmark.

## Examples

```bash
python scripts/train.py --config celebahq --data-root /path/to/shards --gpus 1 \
  data.batch_size=4 data.val_batch_size=4 data.sample_fid_bs=1
```

The loader repeats the shard stream. Its rank/worker split requires enough
shards for the requested distributed layout. Worker count and shard patterns
can be overridden using `data.num_workers`, `data.val_num_workers`,
`data.train.shards` and `data.validation.shards`.
