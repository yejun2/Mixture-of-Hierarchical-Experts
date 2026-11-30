#!/usr/bin/env python3
"""Offline publication guard. Report paths/rules, never secret values.

Use --staged immediately before committing to scan Git's index contents.
The default checks tracked plus non-ignored untracked publication candidates.
"""

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.security_utils import SECRET_VALUES

PATTERNS = {
    **SECRET_VALUES,
    "credential-assignment": re.compile(
        r'''(?im)^\s*["']?(?:api[_-]?key|access[_-]?token|password|client[_-]?secret|secret[_-]?key|wandb[_-]?key)["']?\s*[:=]\s*["']?[A-Za-z0-9_/.+-]{20,}'''),
    "legacy-wandb-key": re.compile(r'''(?im)\b(?:key|api_key)\s*[:=]\s*["']?[a-fA-F0-9]{40}\b'''),
    "machine-path": re.compile("/(?:" + "SSD" + r"[0-9]+|workspace/base|home/(?:yjjung|yejun))/"),
}
ARTIFACT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".pkl", ".pickle",
                     ".npy", ".npz", ".h5", ".hdf5", ".zip", ".tar", ".tgz", ".7z",
                     ".so", ".pyc", ".pem", ".key", ".p12", ".pfx", ".cubin", ".ptx"}
PRIVATE_PARTS = {".hydra", ".aws", ".ssh", ".kube", ".docker", "wandb", "__pycache__"}


def scan_content(name, data):
    findings = []
    path = Path(name)
    if (path.suffix.lower() in ARTIFACT_SUFFIXES or PRIVATE_PARTS.intersection(path.parts)
            or path.name.startswith((".env", "id_rsa", "id_ed25519", "service-account", "service_account"))
            and path.name != ".env.example"
            or path.name in {".netrc", ".git-credentials", ".pypirc", ".npmrc", "credentials.json"}):
        findings.append({"path": name, "rule": "private-or-binary-artifact"})
    if len(data) > 10 * 1024 * 1024:
        findings.append({"path": name, "rule": "unexpected-large-file"})
    text = data.decode("utf-8", errors="replace")
    for rule, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            findings.append({"path": name, "rule": rule, "line": text.count("\n", 0, match.start()) + 1})
    if any(0x202a <= ord(char) <= 0x202e or 0x2066 <= ord(char) <= 0x2069 for char in text):
        findings.append({"path": name, "rule": "unicode-bidi-control"})
    return findings


def scan_git_files(command, root, staged):
    selection = ["--cached"] if staged else ["--cached", "--others", "--exclude-standard"]
    names = subprocess.check_output(command + ["ls-files", "-z", *selection], cwd=root)
    paths = sorted(set(name for name in names.decode().split("\0") if name))
    findings = []
    for name in paths:
        path = root / name
        if staged:
            modes = subprocess.check_output(command + ["ls-files", "-s", "--", name], cwd=root)
            if modes.startswith((b"120000", b"160000")):
                findings.append({"path": name, "rule": "symlink-or-submodule"})
                continue
            data = subprocess.check_output(command + ["show", ":" + name], cwd=root)
        else:
            if path.is_symlink():
                findings.append({"path": name, "rule": "symlink"})
                continue
            if not path.is_file():
                findings.append({"path": name, "rule": "missing-or-nonregular-file"})
                continue
            data = path.read_bytes()
        findings.extend(scan_content(name, data))
    return paths, findings


def scan_public_tree(root=ROOT, staged=False):
    root = Path(root)
    if (root / ".git").exists():
        return scan_git_files(["git", "-c", "core.excludesFile=/dev/null"], root, staged)
    if staged:
        raise ValueError("--staged requires an initialized repository")
    with tempfile.TemporaryDirectory(prefix="moh-security-") as temporary:
        git_dir = str(Path(temporary) / "git")
        subprocess.run(["git", "init", "--bare", "--quiet", "--template=", git_dir], check=True)
        return scan_git_files(["git", "-c", "core.excludesFile=/dev/null",
                               "--git-dir", git_dir, "--work-tree", str(root)], root, False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true")
    args = parser.parse_args()
    paths, findings = scan_public_tree(staged=args.staged)
    for finding in findings:
        print(f"FAIL {finding['path']}:{finding.get('line', 0)} [{finding['rule']}]")
    if findings:
        raise SystemExit(1)
    print(f"PASS: {len(paths)} publication files; no detected credentials, private artifacts or machine paths")


if __name__ == "__main__":
    main()
