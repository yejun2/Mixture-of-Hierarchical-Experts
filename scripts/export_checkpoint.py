#!/usr/bin/env python3
"""Export unmodified FP32 EMA tensors from a trusted training checkpoint.

The input is a legacy training pickle. Only use this command with checkpoints
you trust. The exported file uses plain configuration values and tensors, and
can be loaded with torch.load(weights_only=True).
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.checkpoint_utils import FORMAT


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-source-sha256")
    parser.add_argument("--trust-legacy-pickle", action="store_true",
                        help="Required: confirm the input pickle is trusted executable input")
    parser.add_argument("--historical-fid", type=float)
    parser.add_argument("--evaluated-images", type=int)
    args = parser.parse_args()
    if not args.trust_legacy_pickle:
        parser.error("Legacy export requires --trust-legacy-pickle; only convert your own trusted checkpoints")
    if args.output.exists():
        parser.error("Output already exists; choose a new output path")
    source_hash = sha256(args.input)
    if args.expected_source_sha256 and source_hash != args.expected_source_sha256:
        raise ValueError("Source checkpoint checksum does not match")
    original = torch.load(args.input, map_location="cpu", weights_only=False)
    recorded = original["args"]
    if not OmegaConf.is_config(recorded):
        recorded = OmegaConf.create(recorded)
    config = {
        "model": OmegaConf.to_container(recorded.model, resolve=True),
        "data": {"image_size": int(recorded.data.image_size)},
        "is_latent": True,
        "use_latent": True,
        "vae": str(OmegaConf.select(recorded, "vae", default="ema")),
    }
    for field in ("train", "ode", "sde"):
        config[field] = OmegaConf.to_container(recorded[field], resolve=True)
    # Keep the public inference file independent of a machine-specific factory device.
    config["model"]["params"].pop("device", None)
    weights = {}
    for name, tensor in original["ema"].items():
        public_name = name.removeprefix("module.")
        if public_name in weights:
            raise ValueError("Duplicate EMA state-dict key after removing DDP prefix")
        weights[public_name] = tensor.detach().cpu().contiguous()
    metadata = {"source_sha256": source_hash, "train_steps": int(original["train_steps"]),
                "tensor_entries": len(weights), "weight_bytes": sum(t.numel() * t.element_size() for t in weights.values())}
    if bool(OmegaConf.select(recorded, "model.params.has_text", default=False)):
        config["data"]["name"] = str(recorded.data.name)
        metadata["inference"] = {
            "dataset": "coco", "precision": "fp32", "latent_scale": 0.18215,
            "vae": {"model_id": "runwayml/stable-diffusion-v1-5", "subfolder": "vae",
                    "revision": "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"},
            "text_encoder": {"model_id": "runwayml/stable-diffusion-v1-5",
                             "revision": "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"},
        }
    if args.historical_fid is not None:
        metadata["historical_fid"] = args.historical_fid
        metadata["historical_fid_remeasured"] = False
    if args.evaluated_images is not None:
        metadata["historical_real_images"] = args.evaluated_images
        metadata["historical_fake_images"] = args.evaluated_images
    checkpoint = {"format": FORMAT, "ema": weights, "args": config,
                  "train_steps": metadata["train_steps"], "metadata": metadata}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    # Verify the complete export, including every tensor and its dtype.
    exported = torch.load(args.output, map_location="cpu", weights_only=True)
    if exported["ema"].keys() != weights.keys():
        raise RuntimeError("Exported EMA keys differ")
    for name, tensor in weights.items():
        actual = exported["ema"][name]
        if tensor.dtype != actual.dtype or not torch.equal(tensor, actual):
            raise RuntimeError(f"EMA tensor changed during export: {name}")
    metadata.update(filename=args.output.name, sha256=sha256(args.output), bytes=args.output.stat().st_size,
                    all_ema_tensors_bitwise_equal=True,
                    config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest())
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
