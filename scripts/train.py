#!/usr/bin/env python3
"""Launch one of the two public training configurations with Accelerate."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.security_utils import reject_credential_overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=["celebahq", "coco"], default="celebahq")
    parser.add_argument("--data-root", default=os.environ.get("MOH_DATA_ROOT"))
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--port", type=int, default=29500)
    parser.add_argument("--precision", choices=["no", "bf16"], default="bf16")
    parser.add_argument("--vae", help="Local VAE directory, or SD 1.5 root for COCO")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args, overrides = parser.parse_known_args()
    reject_credential_overrides(overrides)
    if not args.data_root:
        parser.error("Set --data-root or MOH_DATA_ROOT to the WebDataset shard directory")
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    command = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes", str(args.gpus),
               "--mixed_precision", args.precision, "--main_process_port", str(args.port)]
    if args.gpus > 1:
        command.append("--multi_gpu")
    command += [str(ROOT / "train_acc.py"), "--config-name", args.config,
                "data.tar_base=" + str(Path(args.data_root).resolve()),
                "mixed_precision=" + args.precision]
    if args.vae:
        command.append("+vae_source=" + str(args.vae))
    if args.local_files_only:
        command.append("+local_files_only=true")
    command += overrides
    if args.dry_run:
        print(shlex.join(command))
        return
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
