#!/usr/bin/env python3
"""Evaluate FID for two explicit image directories; no resizing or cropping."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchmetrics.image.fid import FrechetInceptionDistance


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-dir", type=Path, required=True)
    parser.add_argument("--fake-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=4992)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit < 2:
        parser.error("Use positive batch size and --limit >= 2")
    metric = FrechetInceptionDistance(feature=2048, normalize=False).to(args.device)
    counts = {}
    for name, directory in [("real", args.real_dir), ("fake", args.fake_dir)]:
        files = sorted(p for p in directory.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if len(files) < args.limit:
            parser.error(f"{name} directory has {len(files)} images; --limit requires {args.limit}")
        files = files[:args.limit]
        for start in range(0, len(files), args.batch_size):
            images = []
            for path in files[start:start + args.batch_size]:
                with Image.open(path) as image:
                    images.append(torch.from_numpy(np.array(image.convert("RGB"), copy=True)).permute(2, 0, 1))
            batch = torch.stack(images).to(args.device)
            metric.update(batch, real=name == "real")
        counts[name] = len(files)
    result = {"fid": metric.compute().item(), "counts": counts, "feature": 2048,
              "preprocessing": "RGB uint8, no resizing or cropping", "selection": "sorted filenames"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
