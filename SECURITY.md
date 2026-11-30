# Security and research reproducibility

The pinned environment reproduces the validated research results. It contains
known dependency advisories and is **not a security-cleared deployment stack**.
The [dependency snapshot](results/security_dependencies.json), checked on
2026-11-30, lists affected direct dependencies. Database matches require
individual applicability review; their reported fixed versions are not a
tested compatible replacement environment. Updating Torch, Transformers and
native extensions requires fresh numerical and performance validation.

Use this environment with trusted model files, configuration and datasets on
machines you control. Do not expose the trainer, distributed rendezvous ports,
or model/configuration loaders to untrusted users. PyTorch distributed
communication assumes a trusted network. See
[PyTorch's security policy](https://github.com/pytorch/pytorch/blob/main/SECURITY.md).

## Checkpoints and data

The two official EMA filenames have SHA256 values pinned in the loader. The
loader verifies those bytes before deserialization and permits only the
supported MoH model target with plain, resolved inference configuration.
Renamed or custom exports must come from a source you trust; the filename
check does not authenticate those files. Verify the published hashes yourself
when renaming or transferring assets.

`weights_only=True` reduces pickle exposure but is not a sandbox. In particular,
the pinned Torch 2.4.1 is affected by
[CVE-2025-32434](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6),
whose affected range includes versions through 2.5.1. The fix for that specific
issue starts at 2.6.0; that is not a claim that 2.6.0 resolves every advisory.
Only the checksum-verified, curated EMA exports are prepared public artifacts.
Never distribute raw training checkpoints, optimizer state, Hydra snapshots,
or an experiment directory as an inference download.

The legacy exporter deliberately requires `--trust-legacy-pickle` and executes
trusted pickle input with `weights_only=False`. Use `--expected-source-sha256`
as an additional provenance check. Training resumes use `weights_only=True`;
old checkpoints containing arbitrary Python/OmegaConf objects may require a
separate trusted migration. There is no automatic unsafe fallback.

Public shard loaders decode NumPy with `allow_pickle=False` and JSON as data.
Unused pickle/Torch fields remain opaque bytes. This does not make malformed
images, huge archives, arbitrary Hydra files, or third-party native code safe.
The supplied configurations and local dataset paths are the supported inputs.

## Optional W&B logging

W&B is disabled by default. Enable it with `use_wandb=true`, using
`WANDB_API_KEY` or an existing login for authentication. Credentials in CLI
overrides and configuration are rejected without echoing their values. Keep
credentials out of YAML, saved arguments, Git, issue reports and shell command
examples. Hydra configuration files themselves must be trusted and secret-free.

Opt-in runs send an explicit model/hyperparameter configuration and metrics.
They omit dataset/checkpoint/run paths from that configuration, and disable
automatic console, code, Git-state, machine metadata, system-stat and installed
package capture. Images, real training examples and captions require the
additional `wandb.log_media=true` option. W&B still knows the account/project/run
and sees normal service connection information. Review project visibility and
access before enabling online logging. These defaults do not sanitize existing
runs, old `.wandb` files, or a manual `wandb sync` of earlier experiments.

## Publication and reporting

Run `python scripts/check_security.py`, `python tests/check_security.py` and
`python tests/check_release.py --check-weights` before publication. After
staging files, also run `python scripts/check_security.py --staged`; this
checks index contents, including force-added private artifacts. The scanner
reports paths and rules only and does not send credentials for validation.
Pattern checks cannot detect every possible secret.

Publish the curated tree with a clean, reviewed history. Enable GitHub secret
scanning, push protection, Dependabot alerts and private vulnerability reporting
on the destination repository. Do not make a private research repository public
to publish this release. Never put credentials into Actions secrets unless an
actual authorized workflow needs them; local reproduction needs no GitHub token.
See the [publishing guide](docs/PUBLISHING.md) for remaining release steps.

For a suspected vulnerability, use the destination repository's **Security →
Report a vulnerability** once the maintainer has enabled private reporting.
Do not post working credentials or private checkpoints in a public issue.
If a credential has been shared, revoke/rotate it at its provider; deleting a
file or a Git commit alone does not invalidate it.
