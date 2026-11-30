#!/usr/bin/env python3
"""Generate CelebA or text-conditioned COCO images from a public EMA export."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moh_cuda import BF16Batch1Inference, BF16COCOBatch1Inference
from utils.checkpoint_utils import load_model_from_checkpoint
from utils.inference_utils import (disable_runtime_stats, encode_prompts, load_text_encoder,
                                   load_vae, make_sampler, pixels_from_latents,
                                   SD15, SD15_REVISION, CELEB_VAE, CELEB_VAE_REVISION)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["celebahq", "coco"], default="celebahq")
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--num-images", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--path", choices=["auto", "bf16-graphs", "baseline"], default="auto")
    parser.add_argument("--amp", choices=["auto", "fp32", "bf16"], default="auto")
    parser.add_argument("--prompt", action="append", help="COCO prompt; repeat for multiple captions")
    parser.add_argument("--prompts-file", type=Path, help="JSON string list or one caption per line")
    parser.add_argument("--vae", help="VAE directory, or SD 1.5 root for COCO")
    parser.add_argument("--text-model", help="SD 1.5 root containing tokenizer/ and text_encoder/")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--save-latents", action="store_true")
    args = parser.parse_args()
    if args.num_images < 1 or args.batch_size < 1:
        parser.error("Image count and batch size must be positive")
    if args.steps < 2 or args.atol <= 0 or args.rtol <= 0:
        parser.error("Use --steps >= 2 and positive solver tolerances")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    text_conditioned = args.dataset == "coco"
    args.ckpt = args.ckpt or ROOT / "checkpoints" / ("coco_90000_ema.pt" if text_conditioned else "celebahq_120000_ema.pt")
    args.output_dir = args.output_dir or ROOT / "samples" / args.dataset
    if args.path == "auto":args.path = "baseline" if text_conditioned else "bf16-graphs"
    if args.amp == "auto":args.amp = "fp32" if text_conditioned and args.path == "baseline" else "bf16"
    if args.path == "bf16-graphs" and (args.batch_size != 1 or args.amp != "bf16"):
        parser.error("BF16 graphs require batch size one and --amp bf16")
    prompts = args.prompt or []
    if args.prompts_file:
        content = args.prompts_file.read_text()
        file_prompts = json.loads(content) if args.prompts_file.suffix == ".json" else content.splitlines()
        if not isinstance(file_prompts, list):
            parser.error("--prompts-file must contain a JSON list or one caption per line")
        prompts += file_prompts
    if text_conditioned and (not prompts or not all(isinstance(p, str) for p in prompts)):
        parser.error("COCO requires --prompt or --prompts-file")
    if not text_conditioned and prompts:
        parser.error("Caption inputs require --dataset coco")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.benchmark = True
    model, model_args, channels, size = load_model_from_checkpoint(args.ckpt, torch.device("cuda"))
    if bool(model.has_text) != text_conditioned:
        parser.error("Checkpoint conditioning does not match --dataset")
    disable_runtime_stats(model)
    def noise(seeds):
        return torch.cat([torch.randn(1, channels, size, size,
                          generator=torch.Generator(device="cpu").manual_seed(seed)) for seed in seeds]).cuda()
    if args.path == "bf16-graphs":
        # Preserve CelebA's capture-before-VAE initialization order. COCO
        # needs to wait until its first caption has been encoded.
        predict = None if text_conditioned else BF16Batch1Inference(
            model, noise([args.seed]), torch.zeros(1, device="cuda"))
    else:
        def predict(x, t, **kwargs):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp == "bf16"):
                return model.forward_transport(x, t, **kwargs)
    vae = load_vae(text_conditioned, "cuda", args.vae, args.local_files_only)
    if text_conditioned:
        tokenizer, encoder = load_text_encoder("cuda", args.text_model, args.local_files_only)
    sample = make_sampler(model_args, args.steps, args.atol, args.rtol)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for start in range(0, args.num_images, args.batch_size):
        count = min(args.batch_size, args.num_images - start)
        seeds = list(range(args.seed + start, args.seed + start + count))
        targets = [args.output_dir / f"{seed:06d}.png" for seed in seeds]
        if any(p.exists() or (args.save_latents and p.with_suffix(".pt").exists()) for p in targets):
            raise FileExistsError("Choose a fresh output directory; requested seed files already exist")
        kwargs = {}
        captions = [prompts[(start + index) % len(prompts)] for index in range(count)] if text_conditioned else [None] * count
        if text_conditioned:kwargs["y"] = encode_prompts(captions, tokenizer, encoder, "cuda")
        initial = noise(seeds)
        if predict is None:
            predict = BF16COCOBatch1Inference(model, initial, torch.zeros(1, device="cuda"), kwargs["y"])
        latent = sample(initial, predict, **kwargs)[-1]
        pixels = pixels_from_latents(latent, vae).permute(0, 2, 3, 1).cpu().numpy()
        for index, target in enumerate(targets):
            Image.fromarray(pixels[index]).save(target)
            if args.save_latents:torch.save(latent[index:index + 1].cpu(), target.with_suffix(".pt"))
            records.append({"file": target.name, "seed": seeds[index], "caption": captions[index]})
            print(target.name, flush=True)
    with args.ckpt.open("rb") as stream:checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    (args.output_dir / "sampling.json").write_text(json.dumps({
        "dataset": args.dataset, "checkpoint": args.ckpt.name, "checkpoint_sha256": checkpoint_hash,
        "vae": args.vae or (SD15 if text_conditioned else CELEB_VAE),
        "vae_revision": None if args.vae else (SD15_REVISION if text_conditioned else CELEB_VAE_REVISION),
        "text_model": (args.text_model or SD15) if text_conditioned else None,
        "text_model_revision": SD15_REVISION if text_conditioned and not args.text_model else None,
        "path": args.path, "amp": args.amp,
        "allow_tf32": args.allow_tf32, "batch_size": args.batch_size, "seed_start": args.seed,
        "num_images": args.num_images, "noise_generator": "per-seed CPU torch.Generator",
        "solver": "dopri5", "output_times": args.steps, "atol": args.atol, "rtol": args.rtol,
        "latent_scale": 0.18215, "pixel_conversion": "clamp(127.5*x+128,0,255).uint8",
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "images": records,
    }, indent=2) + "\n")


if __name__ == "__main__":main()
