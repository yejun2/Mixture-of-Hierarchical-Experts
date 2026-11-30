#!/usr/bin/env python3
"""Construct both recorded architectures and strictly load both public EMAs."""

import gc
from pathlib import Path
import sys

from hydra import compose, initialize_config_dir
from omegaconf import open_dict
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.checkpoint_utils import read_checkpoint
from utils.train_utils import get_model


def main():
    torch.set_num_threads(4)
    for name, expected in [("celebahq", 129017751), ("coco", 237832653)]:
        with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
            config = compose(config_name=name)
        with open_dict(config.model.params):
            config.model.params.device = "cpu:0"
        model, channels, size = get_model(config, torch.device("cpu"))
        actual = sum(parameter.numel() for parameter in model.parameters())
        assert actual == expected, (name, actual, expected)
        assert (channels, size) == (4, 32)
        filename = "celebahq_120000_ema.pt" if name == "celebahq" else "coco_90000_ema.pt"
        checkpoint = read_checkpoint(ROOT / "checkpoints" / filename)
        model.load_state_dict(checkpoint["ema"], strict=True)
        del checkpoint
        print("PASS", name, actual, "parameters", flush=True)
        del model
        gc.collect()


if __name__ == "__main__":
    main()
