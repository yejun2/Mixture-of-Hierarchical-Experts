#!/usr/bin/env python3
"""Fixed-seed EMA FID against real images reconstructed from CelebA latents.

Run with torchrun. This records fresh results separately from historical FID.
"""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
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
from moh_cuda import BF16Batch1Inference
from utils.inference_utils import disable_runtime_stats, load_vae, make_sampler, pixels_from_latents
from reproduce_coco import assign_stats, stats


def real_latents(data_root, limit, rank, world):
    index = 0
    for shard in sorted(data_root.glob("train-*.tar")):
        with tarfile.open(shard, "r:") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".latent.npy"):
                    continue
                if index % world == rank:
                    array = np.load(io.BytesIO(archive.extractfile(member).read()), allow_pickle=False)
                    yield index, member.name.removesuffix(".latent.npy"), torch.from_numpy(array.copy())
                index += 1
                if index >= limit:return
    if index < limit:raise ValueError(f"Need {limit} real latents; found {index}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints/celebahq_120000_ema.pt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4992)
    parser.add_argument("--real-samples", type=int, default=19968)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--real-batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amp", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--path", choices=["baseline", "bf16-graphs"], default="baseline")
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--vae")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    rank, world, local_rank = (int(os.environ.get(k, d)) for k, d in
                               [("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)])
    for count in (args.samples, args.real_samples):
        if count < 2 or count % (world * args.real_batch_size):
            parser.error("Counts must be >=2 and divisible by WORLD_SIZE * real-batch-size")
    if args.real_samples < args.samples or args.samples % (world * args.batch_size):
        parser.error("Need real-samples >= samples and divisible generation batches")
    if args.path == "bf16-graphs" and (args.amp != "bf16" or args.batch_size != 1):
        parser.error("BF16 graphs require --amp bf16 and --batch-size 1")
    torch.cuda.set_device(local_rank)
    if world > 1:dist.init_process_group("nccl")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.benchmark = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fake_dir = args.output_dir / "fake"
    fake_dir.mkdir(exist_ok=True)
    metric = FrechetInceptionDistance(feature=2048, normalize=False, sync_on_compute=False).cuda()
    vae = load_vae(False, "cuda", args.vae, args.local_files_only)
    first_real, batch, keys, local_count = None, [], [], 0
    started = time.monotonic()
    for index, key, latent in real_latents(args.data_root, args.real_samples, rank, world):
        batch.append(latent)
        keys.append({"index": index, "key": key})
        if len(batch) == args.real_batch_size:
            # Historical reference images decode the raw, unscaled VAE latent.
            decoded = vae.decode(torch.stack(batch).cuda().float()).sample.float()
            real_pixels = (127.5 * decoded + 128).clamp(0, 255).byte()
            metric.update(real_pixels, real=True)
            local_count += len(batch)
            batch = []
            if local_count == args.samples // world:first_real = stats(metric, "real")
    assert first_real is not None and not batch
    all_real = stats(metric, "real")
    (args.output_dir / f"real_inputs_rank{rank}.json").write_text(json.dumps(keys, indent=2) + "\n")
    print("REAL", rank, local_count, "images", time.monotonic() - started, "seconds", flush=True)
    model, model_args, channels, size = load_model_from_checkpoint(args.ckpt, torch.device("cuda"))
    if model.has_text:raise ValueError("Expected an unconditional CelebA checkpoint")
    disable_runtime_stats(model)
    graph = None
    if args.path == "bf16-graphs":
        example = torch.randn(1, channels, size, size,
                              generator=torch.Generator().manual_seed(args.seed + rank)).cuda()
        graph = BF16Batch1Inference(model, example, torch.zeros(1, device="cuda"))
    sample = make_sampler(model_args)
    indices = list(range(rank, args.samples, world))
    for batch_index, offset in enumerate(range(0, len(indices), args.batch_size)):
        image_indices = indices[offset:offset + args.batch_size]
        noise = torch.cat([torch.randn(1, channels, size, size,
                           generator=torch.Generator().manual_seed(args.seed + index))
                           for index in image_indices]).cuda()
        calls = [0]
        def predict(x, t):
            calls[0] += 1
            if graph is not None:return graph(x, t)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp == "bf16"):
                return model.forward_transport(x, t)
        latent = sample(noise, predict)[-1]
        if not torch.isfinite(latent).all():raise RuntimeError("Nonfinite generated latent")
        pixels = pixels_from_latents(latent, vae)
        metric.update(pixels, real=False)
        for index, array in zip(image_indices, pixels.permute(0, 2, 3, 1).cpu().numpy()):
            target = fake_dir / f"{index:06d}.png"
            if target.exists():raise FileExistsError(target)
            Image.fromarray(array).save(target)
        if batch_index % 5 == 0 or offset + len(image_indices) == len(indices):
            progress = {"rank": rank, "done": offset + len(image_indices), "total": len(indices),
                        "elapsed_seconds": time.monotonic() - started, "last_nfe": calls[0]}
            (args.output_dir / f"progress_rank{rank}.json").write_text(json.dumps(progress) + "\n")
            print("PROGRESS", json.dumps(progress), flush=True)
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
        result = {"dataset": "celebahq", "checkpoint": args.ckpt.name, "checkpoint_sha256": digest,
                  "amp": args.amp, "allow_tf32": args.allow_tf32, "world_size": world,
                  "batch_per_gpu": args.batch_size, "seed": args.seed, "torch": torch.__version__,
                  "gpu": torch.cuda.get_device_name(), "path": args.path,
                  "real_selection": "deterministic prefix of sorted training-shard latents, decoded in FP32",
                  "noise": "per-image CPU generator seeded with seed + global index",
                  "fid_balanced": fid_balanced, "balanced_counts": {"real": args.samples, "fake": args.samples},
                  "fid_more_real": fid_more_real, "more_real_counts": {"real": args.real_samples, "fake": args.samples},
                  "fid_legacy_duplicate_fake": fid_legacy,
                  "legacy_effective_counts": {"real": args.real_samples, "fake": args.samples * world},
                  "historical_fid": 7.991929054260254, "historical_rng_state_available": False,
                  "elapsed_seconds": time.monotonic() - started}
        torch.save({"first_real": [v.cpu() for v in first_real], "all_real": [v.cpu() for v in all_real],
                    "fake": [v.cpu() for v in fake]}, args.output_dir / "fid_stats.pt")
        (args.output_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n")
        print("RESULT", json.dumps(result), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":main()
