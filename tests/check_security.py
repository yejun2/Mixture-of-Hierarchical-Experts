#!/usr/bin/env python3
"""Offline regression checks for publication and checkpoint/data trust boundaries."""

from copy import deepcopy
import io
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from omegaconf import OmegaConf
import torch
import webdataset as wds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.safe_decode import metadata_decoder
from scripts.check_security import scan_content, scan_public_tree
from scripts.prepare_coco import maybe_extract_local_zips
from utils.checkpoint_utils import FORMAT, MODEL_TARGET, read_checkpoint, validate_checkpoint
from utils.security_utils import (log_media_enabled, reject_credentials,
                                 reject_credential_overrides, wandb_config, wandb_settings)


class HarmlessPickle:
    def __reduce__(self):
        return str, ("decoded-by-pickle",)


def configuration():
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
        return compose(config_name="coco")


class SecurityChecks(unittest.TestCase):
    def test_credential_guards_redact_and_preserve_revision_hashes(self):
        canaries = ["gh" + "p_" + "Q9" * 20, "wandb_" + "v1_" + "x1" * 25,
                    "AK" + "IA" + "Z" * 16, "hf" + "_" + "x7" * 20]
        for value in canaries:
            self.assertTrue(scan_content("settings.yaml", ("value: " + value).encode()))
            with self.assertRaises(ValueError) as error:
                reject_credentials({"nested": [value]})
            self.assertNotIn(value, str(error.exception))
        with self.assertRaises(ValueError):
            reject_credential_overrides(["+wandb.key=" + "a7" * 20])
        reject_credentials({"revision": "c8" * 20, "tokenizer": "clip", "key": None})

    def test_launcher_rejects_secret_before_dry_run_or_hydra(self):
        value = "gh" + "p_" + "Q9" * 20
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/train.py"),
                                     "--data-root", directory, "--dry-run", "+wandb.key=" + value],
                                    cwd=directory, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn(value, result.stdout + result.stderr)
            self.assertFalse((Path(directory) / "outputs").exists())

    def test_staged_guard_reads_index_and_catches_force_added_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "--quiet", "--template=", directory], check=True)
            value = "gh" + "p_" + "Q9" * 20
            path = root / "settings.yaml"
            path.write_text("value: " + value)
            subprocess.run(["git", "add", "settings.yaml"], cwd=root, check=True)
            path.write_text("clean: true")
            (root / "private.pt").write_bytes(b"not-a-checkpoint")
            subprocess.run(["git", "add", "private.pt"], cwd=root, check=True)
            _, findings = scan_public_tree(root, staged=True)
            self.assertTrue(any(item["rule"] == "github-token" for item in findings))
            self.assertTrue(any(item["rule"] == "private-or-binary-artifact" for item in findings))
            self.assertNotIn(value, str(findings))

    def test_wandb_payload_omits_local_paths_and_media_requires_opt_in(self):
        args = configuration()
        args.data.tar_base = "/private/data/path"
        args.ckpt = "/private/checkpoint/path"
        args.use_wandb = True
        payload = wandb_config(args)
        self.assertNotIn("/private/", str(payload))
        self.assertNotIn("wandb", payload)
        self.assertFalse(log_media_enabled(args))
        args.wandb.log_media = True
        self.assertTrue(log_media_enabled(args))
        settings = wandb_settings()
        self.assertEqual(settings.console, "off")
        self.assertFalse(settings.x_save_requirements)
        for field in ("disable_code", "disable_git", "x_disable_meta", "x_disable_stats",
                      "x_disable_machine_info"):
            self.assertTrue(getattr(settings, field))

    def test_checkpoint_metadata_cannot_select_arbitrary_factories_or_resolvers(self):
        args = {"model": {"target": MODEL_TARGET}, "data": {}, "is_latent": True,
                "use_latent": True, "vae": "ema", "train": {}, "ode": {}, "sde": {}}
        checkpoint = {"format": FORMAT, "ema": {"weight": torch.ones(1)},
                      "args": args, "train_steps": 0, "metadata": {}}
        validate_checkpoint(checkpoint)
        bad = deepcopy(checkpoint)
        bad["args"]["model"]["target"] = "subprocess.Popen"
        with self.assertRaises(ValueError):
            validate_checkpoint(bad)
        bad = deepcopy(checkpoint)
        bad["args"]["vae"] = "${oc.env:SECURITY_TEST_PLACEHOLDER}"
        with self.assertRaises(ValueError):
            validate_checkpoint(bad)

    def test_public_checksum_is_checked_before_deserialization(self):
        with tempfile.TemporaryDirectory() as directory:
            filenames = ("moh_celebahq_ema.pt", "moh_coco_ema.pt",
                         "celebahq_120000_ema.pt", "coco_90000_ema.pt")
            for filename in filenames:
                with self.subTest(filename=filename):
                    path = Path(directory) / filename
                    path.write_bytes(b"altered-public-export")
                    with patch("utils.checkpoint_utils.torch.load") as loader:
                        with self.assertRaisesRegex(ValueError, "checksum"):
                            read_checkpoint(path)
                        loader.assert_not_called()

    def test_dataset_decoding_leaves_pickle_opaque_and_rejects_object_numpy(self):
        features = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        buffer = io.BytesIO()
        np.save(buffer, features, allow_pickle=False)
        opaque = pickle.dumps(HarmlessPickle())
        decoder = wds.autodecode.Decoder([], post=[metadata_decoder])
        sample = decoder({"latent.npy": buffer.getvalue(), "caption.json": b'["caption"]',
                          "extra.pkl": opaque, "extra.pyd": opaque, "extra.pth": opaque})
        np.testing.assert_array_equal(sample["latent.npy"], features)
        self.assertEqual(sample["caption.json"], ["caption"])
        for key in ("extra.pkl", "extra.pyd", "extra.pth"):
            self.assertIsInstance(sample[key], bytes)
            self.assertEqual(sample[key], opaque)
        buffer = io.BytesIO()
        np.save(buffer, np.array([HarmlessPickle()], dtype=object), allow_pickle=True)
        with self.assertRaises(ValueError):
            metadata_decoder(".npy", buffer.getvalue())

    def test_zip_preflight_prevents_traversal_before_any_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "train2014.zip"
            with zipfile.ZipFile(archive, "w") as handle:
                handle.writestr("train2014/safe.txt", "safe")
                handle.writestr("../outside.txt", "unsafe")
            with self.assertRaises(ValueError):
                maybe_extract_local_zips(root)
            self.assertFalse((root / "train2014").exists())
            with zipfile.ZipFile(archive, "w") as handle:
                handle.writestr("train2014/safe.txt", "safe")
            maybe_extract_local_zips(root)
            self.assertEqual((root / "train2014/safe.txt").read_text(), "safe")

    def test_release_training_checkpoint_can_resume_without_python_objects(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = torch.optim.AdamW([parameter], lr=1e-4)
        parameter.square().sum().backward()
        optimizer.step()
        checkpoint = {"model": {"weight": parameter.detach()},
                      "ema": {"weight": parameter.detach().clone()}, "opt": optimizer.state_dict(),
                      "args": OmegaConf.to_container(configuration(), resolve=True),
                      "train_steps": 1, "best_fid": 99.0}
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        buffer.seek(0)
        restored = torch.load(buffer, map_location="cpu", weights_only=True)
        self.assertTrue(torch.equal(restored["model"]["weight"], checkpoint["model"]["weight"]))
        optimizer.load_state_dict(restored["opt"])
        self.assertEqual(restored["train_steps"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
