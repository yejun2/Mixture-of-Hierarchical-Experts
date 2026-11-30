#!/usr/bin/env python3
"""Distributed COCO EMA FID evaluation with explicit, nonduplicated counts.

Run with torchrun. Captions come from the supplied training shards. Historical
training RNG state was not saved, so this is a fixed-seed reevaluation.
"""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tarfile
import time

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torchmetrics.image.fid import FrechetInceptionDistance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.checkpoint_utils import load_model_from_checkpoint
from moh_cuda import BF16COCOBatch1Inference
from utils.inference_utils import disable_runtime_stats, load_vae, make_sampler, pixels_from_latents


def shard_records(data_root, limit, rank, world, caption_limit):
    """Read a deterministic prefix, assigning each sample to exactly one rank."""
    index = 0
    for shard in sorted(data_root.glob("train-*.tar")):
        with tarfile.open(shard, "r:") as archive:
            key, fields = None, {}
            for member in archive:
                if not member.isfile():continue
                prefix, suffix = member.name.split(".", 1)
                if prefix != key:
                    if key is not None:
                        if index % world == rank:yield index, key, fields
                        index += 1
                        if index >= limit:return
                    key, fields = prefix, {}
                wanted = suffix == "image.jpg" or (index < caption_limit and suffix in ("caption_feature.npy", "caption.json"))
                if index % world == rank and wanted:
                    fields[suffix] = archive.extractfile(member).read()
            if key is not None:
                if index % world == rank:yield index, key, fields
                index += 1
                if index >= limit:return
    if index < limit:raise ValueError(f"Need {limit} records, found {index}")


def stats(metric, prefix):
    return [getattr(metric, prefix + field).clone() for field in
            ("_features_sum", "_features_cov_sum", "_features_num_samples")]


def assign_stats(metric, prefix, values):
    for field, value in zip(("_features_sum", "_features_cov_sum", "_features_num_samples"), values):
        getattr(metric, prefix + field).copy_(value)
    metric._computed = None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints/coco_90000_ema.pt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4992)
    parser.add_argument("--real-samples", type=int, default=19968)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--real-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amp", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--path", choices=["baseline", "bf16-graphs"], default="baseline")
    parser.add_argument("--caption-choice-batch-size", type=int,
                        help="Caption RNG grouping, independent of denoiser batch size (default: batch-size)")
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--vae")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--no-save-images", action="store_true")
    args = parser.parse_args()
    if args.caption_choice_batch_size is None:args.caption_choice_batch_size = args.batch_size
    if min(args.batch_size, args.caption_choice_batch_size, args.real_batch_size) < 1:
        parser.error("Batch sizes must be positive")
    if args.path == "bf16-graphs" and (args.amp != "bf16" or args.batch_size != 1):
        parser.error("BF16 graphs require --amp bf16 and --batch-size 1")
    rank, world, local_rank = (int(os.environ.get(k, d)) for k, d in
                               [("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)])
    for count in (args.samples, args.real_samples):
        if count < 2 or count % (world * args.real_batch_size):
            parser.error("Counts must be >=2 and divisible by WORLD_SIZE * real-batch-size")
    if args.real_samples < args.samples or args.samples % (world * args.batch_size):
        parser.error("Need real-samples >= samples and samples divisible by WORLD_SIZE * batch-size")
    torch.cuda.set_device(local_rank)
    if world > 1:dist.init_process_group("nccl")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.benchmark = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fake_dir = args.output_dir / "fake"
    if not args.no_save_images:fake_dir.mkdir(exist_ok=True)
    metric = FrechetInceptionDistance(feature=2048, normalize=False, sync_on_compute=False).cuda()
    caption_inputs, real_batch, first_real = [], [], None
    local_real_count = 0
    start_time = time.monotonic()
    for index, key, fields in shard_records(args.data_root, args.real_samples, rank, world, args.samples):
        with Image.open(io.BytesIO(fields["image.jpg"])) as image:
            real_batch.append(torch.from_numpy(np.array(image.convert("RGB"), copy=True)).permute(2, 0, 1))
        if index < args.samples:
            features = np.load(io.BytesIO(fields["caption_feature.npy"]), allow_pickle=False)
            logical_batch = (index // world) // args.caption_choice_batch_size
            choice = random.Random(args.seed + logical_batch * world + rank).randrange(features.shape[0])
            captions = json.loads(fields["caption.json"])
            caption_inputs.append((index, key, choice, captions[choice], torch.from_numpy(features[choice].copy())))
        if len(real_batch) == args.real_batch_size:
            metric.update(torch.stack(real_batch).cuda(), real=True)
            local_real_count += len(real_batch)
            real_batch = []
            if local_real_count == args.samples // world:first_real = stats(metric, "real")
    assert not real_batch and first_real is not None
    all_real = stats(metric, "real")
    print("REAL", rank, local_real_count, "images", time.monotonic() - start_time, "seconds", flush=True)
    model, model_args, channels, size = load_model_from_checkpoint(args.ckpt, torch.device("cuda"))
    if not model.has_text:raise ValueError("Expected a text-conditioned COCO checkpoint")
    disable_runtime_stats(model)
    vae = load_vae(True, "cuda", args.vae, args.local_files_only)
    sample = make_sampler(model_args)
    graph = None
    records, nfe_counts = [], []
    for batch_index, offset in enumerate(range(0, len(caption_inputs), args.batch_size)):
        batch = caption_inputs[offset:offset + args.batch_size]
        y = torch.stack([row[4] for row in batch]).cuda()
        noise = torch.cat([torch.randn(1, channels, size, size,
                           generator=torch.Generator().manual_seed(args.seed + row[0])) for row in batch]).cuda()
        calls = [0]
        if args.path == "bf16-graphs" and graph is None:
            graph = BF16COCOBatch1Inference(model, noise, torch.zeros(1, device="cuda"), y)
        def predict(x, t, **kwargs):
            calls[0] += 1
            if graph is not None:
                return graph(x, t, **kwargs)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp == "bf16"):
                return model.forward_transport(x, t, **kwargs)
        latent = sample(noise, predict, y=y)[-1]
        pixels = pixels_from_latents(latent, vae)
        if not torch.isfinite(latent).all():raise RuntimeError("Nonfinite generated latent")
        metric.update(pixels, real=False)
        nfe_counts.append(calls[0])
        arrays = pixels.permute(0, 2, 3, 1).cpu().numpy()
        for row, array in zip(batch, arrays):
            target = fake_dir / f"{row[0]:06d}.png"
            if not args.no_save_images:
                if target.exists():raise FileExistsError(target)
                Image.fromarray(array).save(target)
            records.append({"index": row[0], "key": row[1], "caption_index": row[2],
                            "caption": row[3], "seed": args.seed + row[0]})
        if batch_index % 5 == 0 or offset + len(batch) == len(caption_inputs):
            progress = {"rank": rank, "done": offset + len(batch), "total": len(caption_inputs),
                        "elapsed_seconds": time.monotonic() - start_time, "last_nfe": calls[0]}
            (args.output_dir / f"progress_rank{rank}.json").write_text(json.dumps(progress) + "\n")
            print("PROGRESS", json.dumps(progress), flush=True)
    (args.output_dir / f"inputs_rank{rank}.json").write_text(json.dumps(records, indent=2) + "\n")
    fake = stats(metric, "fake")
    for values in (first_real, all_real, fake):
        for value in values:
            if world > 1:dist.all_reduce(value)
    if rank == 0:
        assign_stats(metric, "fake", fake)
        assign_stats(metric, "real", first_real)
        fid_balanced = metric.compute().item()
        assign_stats(metric, "real", all_real)
        fid_more_real = metric.compute().item()
        assign_stats(metric, "fake", [v * world for v in fake])
        fid_legacy = metric.compute().item()
        with args.ckpt.open("rb") as stream:digest = hashlib.file_digest(stream, "sha256").hexdigest()
        result = {"checkpoint": args.ckpt.name, "checkpoint_sha256": digest,
                  "amp": args.amp, "allow_tf32": args.allow_tf32, "world_size": world,
                  "path": args.path, "caption_choice_batch_size": args.caption_choice_batch_size,
                  "batch_per_gpu": args.batch_size, "seed": args.seed, "torch": torch.__version__,
                  "gpu": torch.cuda.get_device_name(), "caption_source": "stored training-shard CLIP features",
                  "real_selection": "deterministic prefix of sorted train shards",
                  "noise": "per-image CPU generator seeded with seed + global index",
                  "fid_balanced": fid_balanced, "balanced_counts": {"real": args.samples, "fake": args.samples},
                  "fid_more_real": fid_more_real, "more_real_counts": {"real": args.real_samples, "fake": args.samples},
                  "fid_legacy_duplicate_fake": fid_legacy,
                  "legacy_effective_counts": {"real": args.real_samples, "fake": args.samples * world},
                  "historical_fid": 20.004629135131836, "historical_rng_state_available": False,
                  "elapsed_seconds": time.monotonic() - start_time}
        torch.save({"first_real": [v.cpu() for v in first_real], "all_real": [v.cpu() for v in all_real],
                    "fake": [v.cpu() for v in fake]}, args.output_dir / "fid_stats.pt")
        (args.output_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n")
        print("RESULT", json.dumps(result), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":main()
