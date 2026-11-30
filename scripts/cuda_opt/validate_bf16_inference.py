#!/usr/bin/env python3
"""Require exact agreement with original BF16 inference and ODE generation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import types

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from moh_cuda import BF16Batch1Inference, BF16COCOBatch1Inference
from scripts.benchmark_inference_latency import load_model_from_checkpoint, set_module_attr, set_runtime_stats
from transport import Sampler, create_transport


def noise(seed, channels, size):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(1, channels, size, size, generator=generator).cuda()


def compare(reference, actual):
    difference = reference.float() - actual.float()
    return {
        "equal": torch.equal(reference, actual),
        "finite": bool(torch.isfinite(reference).all() and torch.isfinite(actual).all()),
        "max_abs": difference.abs().max().item(),
        "relative_l2": (difference.norm() / reference.float().norm().clamp_min(1e-12)).item(),
    }


class RouteRecorder:
    def __init__(self, model):
        self.current = None
        self.names = {}
        for name, module in model.named_modules():
            self.names[id(module)] = name
            kind = module.__class__.__name__
            if kind not in ("RoutedEncoderMambaDepthProcessor", "RoutedCompressionDownsample2d"):
                continue
            def record(mod, args, kwargs, name=name):
                if self.current is not None:
                    logits = kwargs.get("router_logits", kwargs.get("external_logits"))
                    if logits is None and mod.__class__.__name__ == "RoutedCompressionDownsample2d":
                        logits = mod.router(args[1], args[0])
                    self.current[name] = int(logits[0].argmax().item())
            module.register_forward_pre_hook(record, with_kwargs=True)
        original = model._select_dynamic_bottleneck_resolutions
        def select(_model, *args, **kwargs):
            result = original(*args, **kwargs)
            if self.current is not None:
                self.current["decoder"] = int(result[0][0].item())
            return result
        model._select_dynamic_bottleneck_resolutions = types.MethodType(select, model)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--timesteps", type=int, default=9)
    parser.add_argument("--sample-seeds", default="0,1,2,3")
    parser.add_argument("--trajectory-check", action="store_true")
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--caption-features", type=Path,
                        help="COCO .npy array [captions, tokens, features], without re-encoding")
    parser.add_argument("--vae", help="Optional local diffusers VAE directory for pixel comparisons")
    args = parser.parse_args()
    if args.seeds < 1 or args.timesteps < 2:
        parser.error("Use at least one seed and two timesteps")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "results.json"
    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)
    checkpoint = Path(args.ckpt).resolve()
    checkpoint_stat = checkpoint.stat()
    model, _, channels, size = load_model_from_checkpoint(checkpoint, torch.device("cuda"), "ema")
    set_runtime_stats(model, False)
    for attr in ("use_fused_groupnorm_gelu", "use_compression_router_batch1_fast_path",
                 "use_encoder_depth_batch1_fast_path", "use_encoder_depth_cuda_graph"):
        set_module_attr(model, attr, False)
    model.use_dynamic_bottleneck_batch1_fast_path = False
    captions = None
    if args.caption_features:
        import numpy as np
        array = np.load(args.caption_features, allow_pickle=False)
        if array.ndim != 3 or array.shape[0] < 2 or not np.issubdtype(array.dtype, np.floating):
            parser.error("Caption features must contain at least two floating-point [tokens, features] arrays")
        captions = torch.from_numpy(array.copy()).cuda()
        if not torch.isfinite(captions).all():
            parser.error("Caption features must be finite")
    if bool(model.has_text) != (captions is not None):
        parser.error("Text checkpoints require --caption-features; unconditional checkpoints reject it")
    def caption(seed):
        return None if captions is None else captions[seed % len(captions):seed % len(captions) + 1]
    recorder = RouteRecorder(model)
    def eager(x, t, y=None):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model.forward_transport(x, t, y=y)
    result = {
        "checkpoint": str(checkpoint), "weights": "ema", "amp": "bf16", "batch_size": 1,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "allow_tf32": args.allow_tf32, "cudnn_benchmark": True,
        "has_text": bool(model.has_text),
        "caption_features_sha256": hashlib.sha256(args.caption_features.read_bytes()).hexdigest() if captions is not None else None,
        "criterion": "torch.equal; no relaxed tolerance",
        "source_sha256": {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (REPO / "model_hierarchy_hybrid.py", *sorted((REPO / "moh_cuda").glob("*.py")))},
        "forward": [], "forced_encoder_branches": [], "forced_decoder_routes": [], "sampling": [],
    }
    def save():
        report_path.write_text(json.dumps(result, indent=2) + "\n")
    times = sorted(set(torch.linspace(0, 1, args.timesteps).tolist() + [.29428574442863464]))
    cases = []
    for seed in range(args.seeds):
        x = noise(seed, channels, size)
        for value in times:
            t = torch.tensor([value], device="cuda")
            recorder.current = {}
            if not model.use_dynamic_bottleneck:recorder.current["decoder"] = int(model.decoder_anchor_resolution)
            reference = eager(x, t, caption(seed)).clone()
            routes, recorder.current = recorder.current, None
            cases.append((seed, x, t, reference, routes))
    print("BASELINE", len(cases), "cases", flush=True)
    inputs = (model, cases[0][1], cases[0][2])
    runner = BF16COCOBatch1Inference(*inputs, caption(0)) if model.has_text else BF16Batch1Inference(*inputs)
    result["memory_after_capture_mib"] = {
        "allocated": torch.cuda.memory_allocated() / 2**20,
        "reserved": torch.cuda.memory_reserved() / 2**20,
    }
    for seed, x, t, reference, routes in cases:
        actual = runner(x, t, y=caption(seed))
        actual_routes = {recorder.names[id(spec[1])]: branch
                         for spec, branch in zip(runner.specs, runner.last_encoder_routes)}
        actual_routes["decoder"] = runner.last_decoder_route
        metrics = compare(reference, actual)
        result["forward"].append({"seed": seed, "t": t.item(), **metrics,
                                  "route_match": actual_routes == routes,
                                  "routes": actual_routes, "baseline_routes": routes})
    print("FORWARD", sum(r["equal"] for r in result["forward"]), "/", len(cases), "exact", flush=True)
    save()

    # Exercise every captured branch, including experts not selected naturally.
    x, t = cases[0][1:3]
    y = caption(0)
    for index, (kind, processor, resolution, _) in enumerate(runner.specs):
        for branch_idx in range(len(runner.encoder_graphs[index])):
            runner(x, t, y=y)
            logits = torch.full_like(runner.logits[index], -2)
            logits[:, branch_idx] = 2
            context = runner.contexts[index].clone()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if kind == "edr":
                    reference, _ = processor(context, runner.condition, text=runner.encoder_text, router_logits=logits)
                else:
                    reference, _ = processor(context, runner.condition, external_logits=logits,
                                             channel_gate=runner.channel_gates[index])
                    if model.has_text:
                        reference = runner.processors[index](reference, runner.condition, text=runner.encoder_text)[0]
            reference = reference.clone()
            runner.logits[index].copy_(logits)
            runner.encoder_graphs[index][branch_idx].replay()
            actual = runner.contexts[index + 1].clone()
            result["forced_encoder_branches"].append({"kind": kind, "resolution": resolution,
                                                       "branch": branch_idx, **compare(reference, actual)})
    runner(x, t, y=y)
    for route, graph in zip(runner.routes, runner.decoder_graphs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            reference = runner._decode(model, route, runner.decoder_inputs).clone()
        graph.replay()
        result["forced_decoder_routes"].append({"route": route, **compare(reference, runner.output)})
    owned = runner(x, t, y=y)
    snapshot = owned.clone()
    runner(noise(args.seeds + 100, channels, size), t, y=y)
    result["returned_output_retains_storage"] = torch.equal(owned, snapshot)
    print("FORCED", len(result["forced_encoder_branches"]), "encoder branches,",
          len(result["forced_decoder_routes"]), "decoder routes", flush=True)
    save()

    if captions is not None:
        # Same x/t, changing captions in-place and then restoring the first.
        # This catches stale graph inputs, including the decoder's raw text.
        mutable = caption(0).clone()
        outputs, checks = [], []
        for index in [*range(len(captions)), 0]:
            mutable.copy_(caption(index))
            reference = eager(x, t, mutable).clone()
            actual = runner(x, t, y=mutable)
            checks.append({"caption_index": index, **compare(reference, actual)})
            outputs.append(actual)
        result["changing_captions"] = checks
        result["caption_changes_output"] = any(not torch.equal(outputs[0], v) for v in outputs[1:-1])
        result["restored_caption_restores_output"] = torch.equal(outputs[0], outputs[-1])
        rejected = []
        for bad in (None, mutable[:, :-1], mutable.to(torch.float16), mutable.cpu()):
            try:
                runner(x, t, y=bad)
            except ValueError:
                rejected.append(True)
            else:
                rejected.append(False)
        result["invalid_captions_rejected"] = all(rejected)
        save()

    vae = None
    if args.vae:
        from diffusers.models import AutoencoderKL
        vae = AutoencoderKL.from_pretrained(args.vae, local_files_only=True).cuda().eval()
    sample = Sampler(create_transport("Linear", "velocity", None, None, None)).sample_ode(
        sampling_method="dopri5", num_steps=250, atol=1e-6, rtol=1e-3
    )
    paired_images = []
    seeds = [int(value) for value in args.sample_seeds.split(",") if value.strip()]
    for seed in seeds:
        initial = noise(seed, channels, size)
        latents, images, pixels, nfes = {}, {}, {}, {}
        y = caption(seed)
        trajectory = {"cases": 0, "equal": True, "max_abs": 0.0, "route_match": True}
        for name in ("baseline", "accelerated"):
            nfes[name] = 0
            def velocity(x, t, **kwargs):
                nfes[name] += 1
                if name == "baseline":
                    return eager(x, t, y)
                value = runner(x, t, y=y)
                if args.trajectory_check:
                    recorder.current = {}
                    if not model.use_dynamic_bottleneck:recorder.current["decoder"] = int(model.decoder_anchor_resolution)
                    expected = eager(x, t, y)
                    expected_routes, recorder.current = recorder.current, None
                    actual_routes = {recorder.names[id(spec[1])]: branch
                                     for spec, branch in zip(runner.specs, runner.last_encoder_routes)}
                    actual_routes["decoder"] = runner.last_decoder_route
                    metric = compare(expected, value)
                    trajectory["cases"] += 1
                    trajectory["equal"] &= metric["equal"]
                    trajectory["route_match"] &= expected_routes == actual_routes
                    trajectory["max_abs"] = max(trajectory["max_abs"], metric["max_abs"])
                return value
            latents[name] = sample(initial.clone(), velocity)[-1].clone()
            if vae is not None:
                decoded = vae.decode(latents[name].float() / .18215).sample.float()
                image = ((decoded + 1) / 2).clamp(0, 1)
                images[name] = image
                pixels[name] = (127.5 * decoded + 128).clamp(0, 255).byte()
        row = {"seed": seed, "nfe": nfes, "latent": compare(latents["baseline"], latents["accelerated"])}
        if args.trajectory_check:
            row["trajectory"] = trajectory
        if images:
            row["release_pixels_equal"] = torch.equal(pixels["baseline"], pixels["accelerated"])
            row["image_float"] = compare(images["baseline"], images["accelerated"])
            row["image_uint8_equal"] = torch.equal((images["baseline"] * 255).round().byte(),
                                                     (images["accelerated"] * 255).round().byte())
            if len(paired_images) < 8:
                paired_images.append((seed, images["baseline"].cpu(), images["accelerated"].cpu()))
        result["sampling"].append(row)
        torch.save({"initial_noise": initial.cpu(), "latents": {k: v.cpu() for k, v in latents.items()},
                    "images": {k: v.cpu() for k, v in images.items()}, "metrics": row},
                   args.output_dir / f"seed_{seed}_outputs.pt")
        print("SAMPLE", json.dumps(row), flush=True)
        save()
    if paired_images:
        from PIL import Image, ImageDraw
        height, width = paired_images[0][1].shape[-2:]
        canvas = Image.new("RGB", (2 * width, len(paired_images) * (height + 24)), "white")
        draw = ImageDraw.Draw(canvas)
        for index, (seed, a, b) in enumerate(paired_images):
            for column, (label, tensor) in enumerate((("Original BF16", a), ("Accelerated BF16", b))):
                top = index * (height + 24)
                draw.text((column * width + 4, top + 4), f"Seed {seed}: {label}", fill="black")
                pixels = (tensor[0].permute(1, 2, 0) * 255).round().byte().numpy()
                canvas.paste(Image.fromarray(pixels), (column * width, top + 24))
        canvas.save(args.output_dir / "paired_samples.png")

    current_stat = checkpoint.stat()
    result["checkpoint_unchanged"] = (checkpoint_stat.st_size, checkpoint_stat.st_mtime_ns) == (current_stat.st_size, current_stat.st_mtime_ns)
    result["passed"] = (
        all(r["equal"] and r["finite"] and r["route_match"] for r in result["forward"])
        and all(r["equal"] and r["finite"] for key in ("forced_encoder_branches", "forced_decoder_routes") for r in result[key])
        and result["returned_output_retains_storage"]
        and all(r["equal"] and r["finite"] for r in result.get("changing_captions", []))
        and all(result.get(key, True) for key in ("caption_changes_output", "restored_caption_restores_output", "invalid_captions_rejected"))
        and all(r["latent"]["equal"] and r["nfe"]["baseline"] == r["nfe"]["accelerated"]
                and r.get("image_float", {"equal": True})["equal"]
                and r.get("image_uint8_equal", True)
                and r.get("release_pixels_equal", True)
                and r.get("trajectory", {"equal": True})["equal"]
                and r.get("trajectory", {"route_match": True})["route_match"] for r in result["sampling"])
        and result["checkpoint_unchanged"]
    )
    save()
    print("PASSED" if result["passed"] else "FAILED", report_path, flush=True)
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
