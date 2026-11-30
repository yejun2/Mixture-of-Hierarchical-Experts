"""Portable, weights-only-loadable EMA checkpoints for the public release."""

from pathlib import Path
import hashlib

import torch
from omegaconf import OmegaConf

from utils.train_utils import get_model, requires_grad
from utils.security_utils import reject_credentials

FORMAT = "moh_ema_v1"
PUBLIC_SHA256 = {
    "celebahq_120000_ema.pt": "0c1d625b9267dbebdf3cb2fdc88f0f3f24354978dad7620480513b060e5bf717",
    "coco_90000_ema.pt": "27639fa796cc15c9157793670f84875ffd1e1ef4cf8c5fdec8879b1b8b20aabb",
    "moh_celebahq_ema.pt": "0c1d625b9267dbebdf3cb2fdc88f0f3f24354978dad7620480513b060e5bf717",
    "moh_coco_ema.pt": "27639fa796cc15c9157793670f84875ffd1e1ef4cf8c5fdec8879b1b8b20aabb",
}
MODEL_TARGET = "model_hierarchy_hybrid.HierarchicalMambaHybrid"


def validate_checkpoint(checkpoint):
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != FORMAT:
        raise ValueError("Expected an exported MoH EMA checkpoint; run scripts/export_checkpoint.py first")
    if set(checkpoint) != {"format", "ema", "args", "train_steps", "metadata"}:
        raise ValueError("Unexpected public checkpoint fields")
    args, weights = checkpoint["args"], checkpoint["ema"]
    if not isinstance(args, dict) or not isinstance(weights, dict) or not weights:
        raise ValueError("Checkpoint must contain plain model configuration and EMA tensors")
    if set(args) != {"model", "data", "is_latent", "use_latent", "vae", "train", "ode", "sde"}:
        raise ValueError("Unexpected inference configuration fields")
    model_config = args.get("model")
    if not isinstance(model_config, dict) or model_config.get("target") != MODEL_TARGET:
        raise ValueError("Checkpoint model target is outside the supported release model")
    if any(not isinstance(name, str) or not isinstance(tensor, torch.Tensor)
           for name, tensor in weights.items()):
        raise ValueError("EMA must be a string-to-tensor state dictionary")
    reject_credentials(args)
    reject_credentials(checkpoint["metadata"])
    # Config embedded in a weight file must not resolve arbitrary environment values.
    def plain(value):
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise ValueError("Configuration keys must be strings")
            for item in value.values():
                plain(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                plain(item)
        elif isinstance(value, str):
            if "${" in value:
                raise ValueError("Checkpoint configuration must be resolved plain values")
        elif value is not None and type(value) not in (bool, int, float):
            raise ValueError("Checkpoint configuration must contain only plain values")
    plain(args)
    plain(checkpoint["metadata"])
    return checkpoint


def read_checkpoint(path):
    """Load trusted exports only; weights_only is not a sandbox on the pinned Torch."""
    path = Path(path)
    # Hash and deserialize the same open file. Public filenames have checksums
    # pinned in source, independent of an adjacent, potentially replaced manifest.
    with path.open("rb") as stream:
        expected = PUBLIC_SHA256.get(path.name)
        if expected and hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Public checkpoint checksum mismatch; refusing to deserialize")
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    return validate_checkpoint(checkpoint)


def load_model_from_checkpoint(checkpoint_path, device, weights_key="ema", model_overrides=None):
    if weights_key != "ema":
        raise ValueError("Public release checkpoints contain EMA inference weights only")
    checkpoint = read_checkpoint(checkpoint_path)
    args = OmegaConf.create(checkpoint["args"])
    args.is_latent = True
    args.use_latent = True
    if model_overrides:
        OmegaConf.set_struct(args.model.params, False)
        for key, value in model_overrides.items():
            if value is not None:
                args.model.params[key] = value
    if torch.device(device).type == "cpu":
        # The legacy constructor treats the exact string 'cpu' specially.
        args.model.params.device = "cpu:0"
    model, channels, size = get_model(args, device)
    model.load_state_dict(checkpoint["ema"], strict=True)
    model.eval()
    requires_grad(model, False)
    return model, args, channels, size
