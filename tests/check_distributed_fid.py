#!/usr/bin/env python3
"""Compare distributed FID against a serial calculation on identical images.

Run with torchrun on at least two GPUs. Unequal local counts also exercise
global count reporting. Inception weights must be available in the hub cache.
"""

import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from torchmetrics.image.fid import FrechetInceptionDistance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from my_metrics import MyMetric


def image_batch(rank, fake):
    generator = torch.Generator().manual_seed(1000 + rank + 100 * fake)
    return torch.randint(0, 256, (rank + 2, 3, 256, 256),
                         dtype=torch.uint8, generator=generator)


@torch.inference_mode()
def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world >= 2
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.set_num_threads(4)
    dist.init_process_group("nccl")
    metric = MyMetric("cuda")
    metric.update_real(image_batch(rank, False).cuda())
    metric.update_fake(image_batch(rank, True).cuda())
    distributed = metric.compute()
    expected_count = sum(r + 2 for r in range(world))
    assert distributed["num_real"] == distributed["num_fake"] == expected_count
    # compute() must restore local states after synchronized calculation.
    assert int(metric.fid.real_features_num_samples) == rank + 2
    assert int(metric.fid.fake_features_num_samples) == rank + 2
    if rank == 0:
        serial = FrechetInceptionDistance(feature=2048, normalize=False,
                                          sync_on_compute=False).cuda()
        for r in range(world):
            serial.update(image_batch(r, False).cuda(), real=True)
            serial.update(image_batch(r, True).cuda(), real=False)
        serial_fid = serial.compute().item()
        difference = abs(serial_fid - distributed["fid"])
        assert difference < 0.02, (serial_fid, distributed, difference)
        print("PASS", json.dumps({"distributed": distributed, "serial_fid": serial_fid,
                                  "absolute_difference": difference,
                                  "world_size": world}), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":main()
