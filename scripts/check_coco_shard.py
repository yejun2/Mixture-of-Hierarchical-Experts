#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets.safe_decode import metadata_decoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate one COCO 2014 text-latent WebDataset shard sample."
    )
    parser.add_argument("shard", type=Path, help="Path to train-*.tar or val-*.tar.")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--captions-per-image", type=int, default=5)
    parser.add_argument("--text-length", type=int, default=77)
    parser.add_argument("--text-dim", type=int, default=768)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.shard.exists():
        raise FileNotFoundError(args.shard)

    import webdataset as wds
    import numpy as np

    sample = next(iter(wds.WebDataset(str(args.shard), shardshuffle=False).decode(
        "pil", post=[metadata_decoder])))
    keys = sorted(key for key in sample.keys() if not key.startswith("__"))
    print("keys:", keys)

    required = ["image.jpg", "img_feature256.npy", "caption_feature.npy", "caption.json"]
    missing = [key for key in required if key not in sample]
    if missing:
        raise KeyError(f"Missing required keys: {missing}")

    image = sample["image.jpg"]
    img_feature = sample["img_feature256.npy"]
    caption_feature = sample["caption_feature.npy"]
    captions = sample["caption.json"]
    if isinstance(captions, bytes):
        captions = json.loads(captions.decode("utf-8"))

    expected_latent_shape = (4, args.image_size // 8, args.image_size // 8)
    expected_caption_shape = (
        args.captions_per_image,
        args.text_length,
        args.text_dim,
    )

    print("image.jpg:", image.size, image.mode)
    print("img_feature256.npy:", img_feature.shape, img_feature.dtype)
    print("caption_feature.npy:", caption_feature.shape, caption_feature.dtype)
    print("caption.json:", type(captions).__name__, len(captions))
    print("first caption:", captions[0] if captions else "")

    if image.size != (args.image_size, args.image_size):
        raise RuntimeError(f"Expected image size {(args.image_size, args.image_size)}, got {image.size}")
    if tuple(img_feature.shape) != expected_latent_shape:
        raise RuntimeError(f"Expected latent shape {expected_latent_shape}, got {img_feature.shape}")
    if tuple(caption_feature.shape) != expected_caption_shape:
        raise RuntimeError(
            f"Expected caption feature shape {expected_caption_shape}, got {caption_feature.shape}"
        )
    if img_feature.dtype != np.float32 or caption_feature.dtype != np.float32:
        raise RuntimeError("Stored latent and caption arrays must be float32")
    if not np.isfinite(img_feature).all() or not np.isfinite(caption_feature).all():
        raise RuntimeError("Stored latent/caption features contain nonfinite values")
    if not isinstance(captions, list) or len(captions) != args.captions_per_image:
        raise RuntimeError(
            f"Expected {args.captions_per_image} caption strings, got {type(captions).__name__}"
        )
    if not all(isinstance(caption, str) for caption in captions):
        raise RuntimeError("caption.json must decode to a list of strings")

    print("OK")


if __name__ == "__main__":
    main()
