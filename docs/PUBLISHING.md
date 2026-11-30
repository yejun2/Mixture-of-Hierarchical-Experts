# Preparing a public GitHub repository

Publish this curated directory as a new repository with a new history. Do not
copy the research repository's `.git` directory or original training checkpoints.
This local preparation has not created a remote repository or pushed files.

The `.gitignore` includes native build output, datasets, generated samples,
experiment logs, environment files and checkpoint binaries. Vendored native
source is deliberately included. Before committing, inspect the staged file
list and run:

```bash
python tests/check_release.py --check-weights
python tests/check_models.py
python tests/check_security.py
python scripts/check_security.py
# After git add, inspect the actual staged contents:
python scripts/check_security.py --staged
```

Upload both `checkpoints/celebahq_120000_ema.pt` and
`checkpoints/coco_90000_ema.pt` to a release or model host. Document their URLs
and SHA256 values in the root README and checkpoint README. Manifests must
accompany the exact binaries. Do not upload the original COCO training
checkpoint or raw Hydra backup: the whitelist-based EMA export is the
prepared public artifact. Retain the historical COCO count caveat and publish
fresh evaluation records separately.

Fill in the paper's confirmed title, authors and publication identifier in
`CITATION.cff`. Check the included license and upstream acknowledgements against
the intended publication metadata. Keep historical FID values distinct from
the completed release validation.

A clean environment installation, target-machine native extension build and
full training from initialization remain separate reproducibility checks. Their current
status is described in [validation](VALIDATION.md).

## Security review

Read [SECURITY.md](../SECURITY.md). The curated files and two exported EMA
artifacts have been checked for credential patterns and private paths; this
does not certify the historical runtime as free of vulnerabilities. The
[dependency snapshot](../results/security_dependencies.json) records outstanding
advisories in seven directly pinned packages. Preserve that disclosure and
validate any replacement environment before claiming its reproduction results.

Before publishing, invalidate any credentials retained in earlier training
configs, backups or service runs, and restrict or sanitize those shared copies.
Never attach a raw training checkpoint or raw Hydra folder to a GitHub release.
Deleting an old run/config does not revoke an exposed key.

Enable secret scanning, push protection, Dependabot alerts and private
vulnerability reporting on the chosen GitHub repository. Review account 2FA,
repository collaborators and token scopes in GitHub settings. These account
and repository controls are not enabled or verified by a local source scan.
The local release has no Git history or remote, and this preparation has not
changed any GitHub/W&B settings or revoked any credential.
