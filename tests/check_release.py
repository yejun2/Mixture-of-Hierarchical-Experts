#!/usr/bin/env python3
"""Check configuration, source syntax and the public checkpoint's contents."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys

from hydra import compose, initialize_config_dir
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-weights", action="store_true")
    args = parser.parse_args()
    for path in ROOT.rglob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    for name in ("default", "celebahq", "coco"):
        with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
            config = compose(config_name=name, overrides=["use_wandb=false"])
        assert not config.use_wandb
        assert "key" not in config.wandb
        assert config.model.target == "model_hierarchy_hybrid.HierarchicalMambaHybrid"
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    assert citation["cff-version"] == "1.2.0" and citation["authors"]
    from scripts.check_security import scan_public_tree
    _, security_findings = scan_public_tree()
    assert not security_findings, security_findings
    forbidden = [re.compile(r"wandb_v1_[A-Za-z0-9_/-]{20,}"),
                 re.compile(r"AKIA[0-9A-Z]{16}"), re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")]
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix in {".pt", ".pyc"} or "__pycache__" in path.parts:
            continue
        text = path.read_text(errors="replace")
        assert not any(pattern.search(text) for pattern in forbidden), f"Credential pattern in {path.relative_to(ROOT)}"
        assert "/" + "SSD4" + "/" not in text and "/" + "workspace" + "/base" not in text, f"Machine path in {path.relative_to(ROOT)}"
    if args.check_weights:
        from utils.checkpoint_utils import read_checkpoint
        weight_path = ROOT / "checkpoints/celebahq_120000_ema.pt"
        checkpoint = read_checkpoint(weight_path)
        assert set(checkpoint) == {"format", "ema", "args", "train_steps", "metadata"}
        assert set(checkpoint["args"]) == {"model", "data", "is_latent", "use_latent", "vae", "train", "ode", "sde"}
        assert checkpoint["train_steps"] == 120000 and len(checkpoint["ema"]) == 810
        config_text = json.dumps(checkpoint["args"])
        assert not any(pattern.search(config_text) for pattern in forbidden)
        assert "/" + "SSD4" + "/" not in config_text and "wandb" not in checkpoint["args"]
        manifest = json.loads(weight_path.with_suffix(".json").read_text())
        with weight_path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == manifest["sha256"]
        coco_path = ROOT / "checkpoints/coco_90000_ema.pt"
        coco = read_checkpoint(coco_path)
        assert coco["train_steps"] == 90000 and len(coco["ema"]) == 934
        assert coco["args"]["model"]["params"]["has_text"]
        assert "wandb" not in coco["args"] and coco["metadata"]["inference"]["vae"]["subfolder"] == "vae"
        coco_text = json.dumps(coco["args"])
        assert not any(pattern.search(coco_text) for pattern in forbidden)
        assert "/" + "SSD4" + "/" not in coco_text
        coco_manifest = json.loads(coco_path.with_suffix(".json").read_text())
        with coco_path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == coco_manifest["sha256"]
    print("PASS: source syntax, offline config composition, citation, credential/path scan" +
          (", public checkpoint schema" if args.check_weights else ""))


if __name__ == "__main__":
    main()
