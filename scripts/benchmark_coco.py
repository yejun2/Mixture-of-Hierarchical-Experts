#!/usr/bin/env python3
"""COCO denoiser and ODE+VAE timing using actual stored caption features.

Run on an otherwise idle GPU. Separate-process paths measure per-path memory;
the paired mode compares BF16 paths sharing native kernel choices. Caption
encoding, model loading, graph capture and warmup are excluded from timing.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moh_cuda import BF16COCOBatch1Inference
from utils.checkpoint_utils import load_model_from_checkpoint
from utils.inference_utils import disable_runtime_stats, load_vae, make_sampler, pixels_from_latents


def summary(values):
    return {"mean": statistics.mean(values), "median": statistics.median(values),
            "min": min(values), "max": max(values)}


def tensor_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def benchmark_pair(args, eager, graph, x, t, captions, noise, sample, vae):
    """Compare BF16 paths with shared kernel choices and alternating order."""
    paths = {"baseline": eager, "bf16-graphs": graph}
    events, wall, outputs = {k: [] for k in paths}, {k: [] for k in paths}, {}
    for predict in paths.values():
        for _ in range(args.warmup):predict(x, t, y=captions[:1])
    torch.cuda.synchronize()
    for index in range(args.iters):
        order = list(paths) if index % 2 == 0 else list(reversed(paths))
        for name in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin = time.perf_counter()
            start.record()
            outputs[name] = paths[name](x, t, y=captions[:1])
            end.record()
            torch.cuda.synchronize()
            wall[name].append((time.perf_counter() - begin) * 1000)
            events[name].append(start.elapsed_time(end))
    forward_equal = torch.equal(outputs["baseline"], outputs["bf16-graphs"])
    def generate(name, index):
        calls = [0]
        def predict(x, t, y=None):
            calls[0] += 1
            return paths[name](x, t, y=y)
        latent = sample(noise(args.seed + index), predict, y=captions[index:index + 1])[-1]
        return latent, pixels_from_latents(latent, vae), calls[0]
    for name in paths:generate(name, 0)
    torch.cuda.synchronize()
    rows = []
    for index in range(args.sampling_iters):
        values, times = {}, {}
        order = list(paths) if index % 2 == 0 else list(reversed(paths))
        for name in order:
            begin = time.perf_counter()
            values[name] = generate(name, index)
            torch.cuda.synchronize()
            times[name] = time.perf_counter() - begin
        a, b = values["baseline"], values["bf16-graphs"]
        rows.append({"seed": args.seed + index, "caption_index": index, "seconds": times,
                     "nfe": {k: v[2] for k, v in values.items()},
                     "latents_equal": torch.equal(a[0], b[0]), "pixels_equal": torch.equal(a[1], b[1]),
                     "finite": bool(torch.isfinite(a[0]).all() and torch.isfinite(b[0]).all())})
    result = {"path": "paired", "amp": "bf16", "batch_size": 1, "allow_tf32": args.allow_tf32,
              "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
              "warmup": args.warmup, "iters": args.iters, "seed": args.seed,
              "forward_equal": forward_equal, "sampling": rows,
              "forward_output_dtype": {k: str(v.dtype) for k, v in outputs.items()},
              "graph_tensor_dtypes": {k: str(getattr(graph, k).dtype)
                  for k in ("static_x", "static_t", "static_y", "condition", "encoder_text")},
              "forward_cuda_event_ms": {k: summary(v) for k, v in events.items()},
              "forward_wall_ms": {k: summary(v) for k, v in wall.items()},
              "sampling_seconds": {k: summary([r["seconds"][k] for r in rows]) for k in paths},
              "timing_scope": "Same-process shared kernel choices; alternating path order, loading/capture/warmup excluded; generation includes ODE+VAE with stored captions",
              "memory_scope": "Both paths and graph buffers coexist; use separate-process records for per-path memory"}
    result["passed"] = forward_equal and all(r["latents_equal"] and r["pixels_equal"] and r["finite"]
        and r["nfe"]["baseline"] == r["nfe"]["bf16-graphs"] for r in rows)
    result["forward_speedup"] = statistics.mean(events["baseline"]) / statistics.mean(events["bf16-graphs"])
    result["sampling_speedup"] = result["sampling_seconds"]["baseline"]["mean"] / result["sampling_seconds"]["bf16-graphs"]["mean"]
    with args.ckpt.open("rb") as stream:result["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    result["checkpoint"] = args.ckpt.name
    result["caption_features_sha256"] = hashlib.sha256(args.caption_features.read_bytes()).hexdigest()
    result["source_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [ROOT / "model_hierarchy_hybrid.py", ROOT / "moh_cuda/coco_bf16_inference.py", Path(__file__)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    if not result["passed"]:raise RuntimeError("Paired timing outputs or NFE differ")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints/coco_90000_ema.pt")
    parser.add_argument("--caption-features", type=Path, required=True, help=".npy array [captions, tokens, features]")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--path", choices=["baseline", "bf16-graphs", "paired"], default="baseline")
    parser.add_argument("--amp", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--sampling-iters", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vae")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if min(args.warmup, args.iters, args.sampling_iters) < 1:
        parser.error("Warmup, timing and sampling counts must be positive")
    if args.path != "baseline" and args.amp != "bf16":
        parser.error("The graph path requires BF16 autocast")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.benchmark = True
    features = np.load(args.caption_features, allow_pickle=False)
    if features.ndim != 3 or not np.issubdtype(features.dtype, np.floating) or not np.isfinite(features).all():
        parser.error("Caption features must be finite floating-point [captions, tokens, features]")
    if len(features) < args.sampling_iters:
        parser.error("Provide at least sampling-iters captions")
    captions = torch.from_numpy(features.copy()).cuda()
    model, model_args, channels, size = load_model_from_checkpoint(args.ckpt, torch.device("cuda"))
    if not model.has_text:parser.error("Expected a COCO text-conditioned checkpoint")
    disable_runtime_stats(model)
    def noise(seed):
        return torch.randn(1, channels, size, size,
                           generator=torch.Generator(device="cpu").manual_seed(seed)).cuda()
    x, t, y = noise(args.seed), torch.tensor([0.5], device="cuda"), captions[:1]
    def eager(x, t, y=None):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp == "bf16"):
            return model.forward_transport(x, t, y=y)
    if args.path == "paired":
        graph = BF16COCOBatch1Inference(model, x, t, y)
        vae = load_vae(True, "cuda", args.vae, args.local_files_only)
        benchmark_pair(args, eager, graph, x, t, captions, noise, make_sampler(model_args), vae)
        return
    if args.path == "bf16-graphs":
        predict = BF16COCOBatch1Inference(model, x, t, y)
    else:
        predict = eager
    for _ in range(args.warmup):predict(x, t, y=y)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    events, wall = [], []
    for _ in range(args.iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin = time.perf_counter()
        start.record()
        value = predict(x, t, y=y)
        end.record()
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - begin) * 1000)
        events.append(start.elapsed_time(end))
    forward_hash = tensor_hash(value)
    memory = {"peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
    vae = load_vae(True, "cuda", args.vae, args.local_files_only)
    sample = make_sampler(model_args)
    def generate(index):
        calls = [0]
        def denoiser(x, t, y=None):
            calls[0] += 1
            return predict(x, t, y=y)
        latent = sample(noise(args.seed + index), denoiser, y=captions[index:index + 1])[-1]
        return latent, pixels_from_latents(latent, vae), calls[0]
    generate(0)  # ODE/VAE warmup, excluded from both timing scopes.
    torch.cuda.synchronize()
    rows = []
    for index in range(args.sampling_iters):
        begin = time.perf_counter()
        latent, pixels, nfe = generate(index)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        if not torch.isfinite(latent).all():raise RuntimeError("Nonfinite generated latent")
        rows.append({"seed": args.seed + index, "caption_index": index, "nfe": nfe,
                     "seconds": elapsed, "latent_sha256": tensor_hash(latent), "pixels_sha256": tensor_hash(pixels)})
    with args.ckpt.open("rb") as stream:digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {"checkpoint": args.ckpt.name, "checkpoint_sha256": digest,
              "path": args.path, "amp": args.amp, "allow_tf32": args.allow_tf32,
              "torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "batch_size": 1,
              "warmup": args.warmup, "iters": args.iters, "seed": args.seed,
              "caption_features_sha256": hashlib.sha256(args.caption_features.read_bytes()).hexdigest(),
              "forward_input": "seeded noise, t=0.5, first stored caption",
              "forward_cuda_event_ms": summary(events), "forward_wall_ms": summary(wall),
              "denoiser_evaluations_per_second": 1000 / statistics.mean(events),
              "forward_output_sha256": forward_hash, "denoiser_memory": memory,
              "forward_output_dtype": str(value.dtype),
              "weight_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
              "sampling_scope": "batch-one ODE + FP32 VAE, precomputed captions; excludes loading/capture/warmup",
              "sampling_seconds": summary([r["seconds"] for r in rows]), "sampling": rows,
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in [ROOT / "model_hierarchy_hybrid.py", ROOT / "moh_cuda/coco_bf16_inference.py", Path(__file__)]}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":main()
