#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import json
import math
import random
import shutil
import stat
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


@dataclass
class Encoders:
    vae: Any
    tokenizer: Any
    text_encoder: Any


def import_runtime_dependencies() -> None:
    global AutoencoderKL, BICUBIC, CLIPTextModel, CLIPTokenizer
    global Image, np, torch, tqdm, wds
    global TF

    import numpy as np  # noqa: F401
    import torch  # noqa: F401
    import torchvision.transforms.functional as TF  # noqa: F401
    import webdataset as wds  # noqa: F401
    from diffusers.models import AutoencoderKL  # noqa: F401
    from PIL import Image  # noqa: F401
    from tqdm import tqdm  # noqa: F401
    from transformers import CLIPTextModel, CLIPTokenizer  # noqa: F401

    try:
        BICUBIC = Image.Resampling.BICUBIC
    except AttributeError:
        BICUBIC = Image.BICUBIC


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert raw MS COCO 2014 into the text-conditioned latent WebDataset "
            "format expected by Mixture-of-Hierarchy-Mamba config/data/coco.yaml."
        )
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/coco2014"),
        help="COCO 2014 root containing train2014/, val2014/, and annotations/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/coco"),
        help="Directory where train-*.tar and val-*.tar shards will be written.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val"),
        default=["train", "val"],
        help="Splits to convert.",
    )
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--samples-per-shard", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--vae-micro-batch-size", type=int, default=4)
    parser.add_argument("--text-batch-size", type=int, default=64)
    parser.add_argument(
        "--captions-per-image",
        type=int,
        default=5,
        help=(
            "Fixed number of captions per image. COCO has mostly five captions; "
            "extras are trimmed and missing captions are padded so batching is stable."
        ),
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="runwayml/stable-diffusion-v1-5",
        help=(
            "Stable Diffusion model id or local directory. The script uses its "
            "vae/, tokenizer/, and text_encoder/ subfolders."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--revision", default="451f4fe16113bff5a5d2269ed5ad43b0592e9a14")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Do not download model files; require them to exist in the HF cache or local model path.",
    )
    parser.add_argument(
        "--max-samples-per-split",
        type=int,
        default=None,
        help="Optional smoke-test cap, e.g. 32.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing shards for the selected splits before writing.",
    )
    parser.add_argument(
        "--extract-zips",
        action="store_true",
        help=(
            "If train2014/, val2014/, or annotations/ are missing, extract local "
            "zip files from --raw-dir. No downloads are performed."
        ),
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.image_size <= 0 or args.image_size % 8 != 0:
        raise ValueError("--image-size must be positive and divisible by 8")
    if args.samples_per_shard <= 0:
        raise ValueError("--samples-per-shard must be >= 1")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be >= 1")
    if args.vae_micro_batch_size <= 0:
        raise ValueError("--vae-micro-batch-size must be >= 1")
    if args.text_batch_size <= 0:
        raise ValueError("--text-batch-size must be >= 1")
    if args.captions_per_image <= 0:
        raise ValueError("--captions-per-image must be >= 1")


def maybe_extract_local_zips(raw_dir: Path) -> None:
    specs = [
        (raw_dir / "train2014.zip", raw_dir / "train2014"),
        (raw_dir / "val2014.zip", raw_dir / "val2014"),
        (raw_dir / "annotations_trainval2014.zip", raw_dir / "annotations"),
    ]
    for zip_path, expected_dir in specs:
        if expected_dir.exists():
            continue
        if not zip_path.exists():
            continue
        if not zipfile.is_zipfile(zip_path):
            raise zipfile.BadZipFile(f"Invalid zip file: {zip_path}")
        print(f"[extract] {zip_path} -> {raw_dir}")
        with zipfile.ZipFile(zip_path) as handle:
            root = raw_dir.resolve()
            for member in handle.infolist():
                relative = Path(member.filename)
                target = (root / relative).resolve()
                if (relative.is_absolute() or ".." in relative.parts
                        or not target.is_relative_to(root)
                        or stat.S_ISLNK(member.external_attr >> 16)):
                    raise ValueError("Unsafe ZIP member; extraction cancelled")
            handle.extractall(raw_dir)


def require_raw_layout(raw_dir: Path, splits: Sequence[str]) -> None:
    required = [raw_dir / "annotations"]
    required.extend(raw_dir / f"{split}2014" for split in splits)
    missing = [path for path in required if not path.exists()]
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "COCO raw layout is incomplete. Missing:\n"
            f"{formatted}\n"
            "If the zip files are present under --raw-dir, rerun with --extract-zips."
        )


def read_coco_split(raw_dir: Path, split: str) -> Tuple[List[dict], Dict[int, List[str]]]:
    ann_path = raw_dir / "annotations" / f"captions_{split}2014.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing caption annotation file: {ann_path}")

    with ann_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    captions_by_image_id: Dict[int, List[str]] = defaultdict(list)
    for ann in data["annotations"]:
        captions_by_image_id[int(ann["image_id"])].append(str(ann["caption"]))

    images = sorted(data["images"], key=lambda item: int(item["id"]))
    images = [item for item in images if captions_by_image_id.get(int(item["id"]))]
    return images, captions_by_image_id


def fixed_caption_list(captions: Sequence[str], n: int) -> List[str]:
    cleaned = [caption.strip() for caption in captions if caption.strip()]
    if not cleaned:
        cleaned = [""]
    if len(cleaned) >= n:
        return cleaned[:n]
    return cleaned + [cleaned[-1]] * (n - len(cleaned))


def center_crop_resize(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    scale = size / min(width, height)
    resized = image.resize(
        (round(width * scale), round(height * scale)),
        resample=BICUBIC,
    )
    left = (resized.width - size) // 2
    top = (resized.height - size) // 2
    return resized.crop((left, top, left + size, top + size))


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def image_to_vae_tensor(image: Image.Image) -> torch.Tensor:
    return TF.to_tensor(image) * 2.0 - 1.0


def encode_jpg_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95, optimize=True)
    return buffer.getvalue()


def encode_npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def encode_images(
    vae: Any,
    pixels: torch.Tensor,
    micro_batch_size: int,
    device: str,
    dtype: torch.dtype,
) -> np.ndarray:
    chunks = []
    with torch.inference_mode():
        for start in range(0, pixels.shape[0], micro_batch_size):
            chunk = pixels[start : start + micro_batch_size].to(
                device=device,
                dtype=dtype,
                non_blocking=True,
            )
            latent = vae.encode(chunk).latent_dist.sample()
            chunks.append(latent.detach().float().cpu())
    return torch.cat(chunks, dim=0).numpy()


def encode_captions(
    tokenizer: Any,
    text_encoder: Any,
    caption_lists: Sequence[Sequence[str]],
    text_batch_size: int,
    device: str,
) -> np.ndarray:
    flat_captions = [caption for captions in caption_lists for caption in captions]
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(flat_captions), text_batch_size):
            texts = flat_captions[start : start + text_batch_size]
            tokens = tokenizer(
                texts,
                truncation=True,
                max_length=tokenizer.model_max_length,
                padding="max_length",
                return_tensors="pt",
            )
            kwargs = {"input_ids": tokens.input_ids.to(device)}
            if getattr(text_encoder.config, "use_attention_mask", False):
                kwargs["attention_mask"] = tokens.attention_mask.to(device)
            hidden = text_encoder(**kwargs).last_hidden_state
            chunks.append(hidden.detach().float().cpu())

    encoded = torch.cat(chunks, dim=0).numpy()
    return encoded.reshape(
        len(caption_lists),
        len(caption_lists[0]),
        encoded.shape[1],
        encoded.shape[2],
    )


def shard_pattern(output_dir: Path, split: str) -> str:
    return str(output_dir / f"{split}-%06d.tar")


def remove_existing_split_shards(output_dir: Path, split: str) -> None:
    for path in output_dir.glob(f"{split}-*.tar"):
        path.unlink()


def load_encoders(args: argparse.Namespace, dtype: torch.dtype) -> Encoders:
    print(f"[model] loading VAE/tokenizer/text_encoder from {args.model_id}")
    vae = AutoencoderKL.from_pretrained(
        args.model_id,
        revision=args.revision,
        subfolder="vae",
        torch_dtype=dtype,
        local_files_only=args.local_files_only,
    ).to(args.device)
    tokenizer = CLIPTokenizer.from_pretrained(
        args.model_id,
        revision=args.revision,
        subfolder="tokenizer",
        local_files_only=args.local_files_only,
    )
    text_encoder = CLIPTextModel.from_pretrained(
        args.model_id,
        revision=args.revision,
        subfolder="text_encoder",
        torch_dtype=dtype,
        local_files_only=args.local_files_only,
    ).to(args.device)
    vae.eval()
    text_encoder.eval()
    return Encoders(vae=vae, tokenizer=tokenizer, text_encoder=text_encoder)


def build_split(
    args: argparse.Namespace,
    split: str,
    encoders: Encoders,
    dtype: torch.dtype,
) -> Tuple[int, int]:
    images, captions_by_image_id = read_coco_split(args.raw_dir, split)
    if args.max_samples_per_split is not None:
        images = images[: args.max_samples_per_split]

    if args.overwrite:
        remove_existing_split_shards(args.output_dir, split)

    image_dir = args.raw_dir / f"{split}2014"
    expected_latent_shape = (4, args.image_size // 8, args.image_size // 8)
    writer = wds.ShardWriter(
        shard_pattern(args.output_dir, split),
        maxcount=args.samples_per_shard,
    )

    keys: List[str] = []
    jpgs: List[bytes] = []
    pixels: List[torch.Tensor] = []
    captions_batch: List[List[str]] = []
    total = 0

    def flush() -> None:
        nonlocal total
        if not keys:
            return

        pixel_batch = torch.stack(pixels, dim=0)
        img_features = encode_images(
            encoders.vae,
            pixel_batch,
            args.vae_micro_batch_size,
            args.device,
            dtype,
        )
        caption_features = encode_captions(
            encoders.tokenizer,
            encoders.text_encoder,
            captions_batch,
            args.text_batch_size,
            args.device,
        )

        if img_features.shape[1:] != expected_latent_shape:
            raise RuntimeError(
                f"Bad img_feature256.npy shape {img_features.shape[1:]}; "
                f"expected {expected_latent_shape}"
            )
        if caption_features.shape[1:] != (
            args.captions_per_image,
            encoders.tokenizer.model_max_length,
            text_encoder_hidden_size(encoders.text_encoder),
        ):
            raise RuntimeError(
                "Bad caption_feature.npy shape "
                f"{caption_features.shape[1:]}; expected "
                f"({args.captions_per_image}, {encoders.tokenizer.model_max_length}, "
                f"{text_encoder_hidden_size(encoders.text_encoder)})"
            )

        for idx, key in enumerate(keys):
            writer.write(
                {
                    "__key__": key,
                    "image.jpg": jpgs[idx],
                    # Raw SD-VAE latent. train_acc.py multiplies it by 0.18215.
                    "img_feature256.npy": encode_npy_bytes(
                        img_features[idx].astype(np.float32)
                    ),
                    "caption_feature.npy": encode_npy_bytes(
                        caption_features[idx].astype(np.float32)
                    ),
                    "caption.json": json.dumps(
                        captions_batch[idx],
                        ensure_ascii=False,
                    ).encode("utf-8"),
                }
            )
            total += 1

        keys.clear()
        jpgs.clear()
        pixels.clear()
        captions_batch.clear()

    try:
        for image_info in tqdm(images, desc=f"COCO {split}2014", unit="img"):
            image_id = int(image_info["id"])
            image_path = image_dir / str(image_info["file_name"])
            if not image_path.exists():
                raise FileNotFoundError(f"Missing image referenced by annotation: {image_path}")

            image = center_crop_resize(load_rgb(image_path), args.image_size)
            captions = fixed_caption_list(
                captions_by_image_id[image_id],
                args.captions_per_image,
            )

            keys.append(f"{split}_{image_id:012d}")
            jpgs.append(encode_jpg_bytes(image))
            pixels.append(image_to_vae_tensor(image))
            captions_batch.append(captions)

            if len(keys) >= args.batch_size:
                flush()
        flush()
    finally:
        writer.close()

    shard_count = math.ceil(total / args.samples_per_shard)
    print(f"[done] {split}: {total} samples, {shard_count} shards")
    if shard_count:
        print(f"[override] data.{split_name_for_hydra(split)}.shards='{split}-{{000000..{shard_count - 1:06d}}}.tar'")
    return total, shard_count


def text_encoder_hidden_size(text_encoder: Any) -> int:
    return int(getattr(text_encoder.config, "hidden_size"))


def split_name_for_hydra(split: str) -> str:
    return "train" if split == "train" else "validation"


def write_manifest(output_dir: Path, summary: Dict[str, Dict[str, int]], args: argparse.Namespace) -> None:
    manifest = {
        "format": "coco2014_text_latent_wds",
        "sample_keys": [
            "image.jpg",
            "img_feature256.npy",
            "caption_feature.npy",
            "caption.json",
        ],
        "image_size": args.image_size,
        "latent_shape": [4, args.image_size // 8, args.image_size // 8],
        "caption_feature_shape": [
            args.captions_per_image,
            77,
            768,
        ],
        "vae_latent_scale_in_shard": "raw; training code multiplies by 0.18215",
        "model_id": args.model_id,
        "revision": args.revision,
        "seed": args.seed,
        "encoding_dtype": args.dtype,
        "vae_sampling": "posterior sample; unscaled latent",
        "splits": summary,
    }
    path = output_dir / "manifest.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(f"[manifest] {path}")


def main() -> None:
    args = parse_args()
    validate_args(args)
    import_runtime_dependencies()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.extract_zips:
        maybe_extract_local_zips(args.raw_dir)
    require_raw_layout(args.raw_dir, args.splits)

    if args.output_dir.exists() and args.overwrite:
        for split in args.splits:
            remove_existing_split_shards(args.output_dir, split)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32

    encoders = load_encoders(args, dtype)
    summary: Dict[str, Dict[str, int]] = {}
    try:
        for split in args.splits:
            samples, shards = build_split(args, split, encoders, dtype)
            summary[split] = {"samples": samples, "shards": shards}
    finally:
        if torch.cuda.is_available() and str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()

    write_manifest(args.output_dir, summary, args)
    print("[training]")
    print(f"  data.tar_base={args.output_dir}")
    print("  data=coco is_latent=true use_latent=true")
    print("  model.params.has_text=true model.params.d_context=768 model.params.n_context_token=77")
    if "val" in summary:
        print(f"  data.validation.shards='val-{{000000..{summary['val']['shards'] - 1:06d}}}.tar'")


if __name__ == "__main__":
    main()
