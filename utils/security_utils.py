"""Credential guards and the explicit configuration sent to optional W&B runs."""

from collections.abc import Mapping
import re


SECRET_VALUE_PATTERNS = {
    "wandb-token": r"wandb_v1_[A-Za-z0-9_/-]{20,}",
    "github-token": r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})",
    "aws-access-key": r"(?:AKIA|ASIA)[A-Z0-9]{16}",
    "private-key": r"-----BEGIN (?:[A-Z0-9 ]* )?PRIVATE KEY-----",
    "google-api-key": r"AIza[0-9A-Za-z_-]{35}",
    "slack-token": r"xox[baprs]-[0-9A-Za-z-]{20,}",
    "hf-token": r"hf_[A-Za-z0-9]{30,}",
    "openai-token": r"sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{40,}",
    "url-password": r"https?://[^\s/:@]+:[^\s/@]+@",
    "signed-url-token": r"[?&](?:X-Amz-Credential|X-Amz-Signature|X-Goog-Signature|access_token|api_key|token)=[A-Za-z0-9%._/-]{8,}",
    "jwt": r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}",
}
SECRET_VALUES = {name: re.compile(pattern) for name, pattern in SECRET_VALUE_PATTERNS.items()}
SECRET_KEY = re.compile(
    r"^(?:key|api[_-]?key|access[_-]?key(?:[_-]?id)?|access[_-]?token|auth[_-]?token|"
    r"password|passwd|secret|client[_-]?secret|secret[_-]?(?:access[_-]?)?key|"
    r"private[_-]?key|credentials|token)$", re.I
)


def reject_credentials(value, path="config"):
    """Reject secret-bearing config without echoing values into errors or logs."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            if SECRET_KEY.fullmatch(str(key)) and item is not None and item != "":
                raise ValueError("Credentials belong in environment variables or account login, not configuration")
            reject_credentials(item, path)
    elif isinstance(value, (list, tuple)):
        for item in value:
            reject_credentials(item, path)
    elif isinstance(value, str) and any(pattern.search(value) for pattern in SECRET_VALUES.values()):
        raise ValueError("Credential-like value rejected; use environment-based authentication")


def reject_credential_overrides(overrides):
    """Run before Hydra can persist command-line overrides or a dry run prints them."""
    for argument in overrides:
        key, separator, value = argument.partition("=")
        if separator:
            reject_credentials({key.lstrip("+").rsplit(".", 1)[-1]: value})
        else:
            reject_credentials(argument)


def wandb_config(args):
    """Send model/hyperparameters and data dimensions, omitting local data/run paths."""
    from omegaconf import OmegaConf

    raw = OmegaConf.to_container(args, resolve=True)
    reject_credentials(raw)
    fields = ("model", "optim", "train", "ode", "sde", "mixed_precision",
              "gradient_accumulation_steps", "global_seed", "ema_rate", "max_grad_norm",
              "allow_tf32", "is_latent", "use_latent", "cfg_scale")
    result = {key: raw[key] for key in fields if key in raw}
    data_fields = ("name", "image_size", "batch_size", "train_steps", "sample_fid_bs",
                   "sample_fid_n", "sample_fid_every", "sample_fid_start_step")
    result["data"] = {key: raw["data"][key] for key in data_fields if key in raw["data"]}
    return result


def wandb_settings():
    """Metrics by default: no console, code, Git diff, or automatic machine stats."""
    import wandb

    return wandb.Settings(console="off", disable_code=True, disable_git=True,
                          save_code=False, x_disable_meta=True, x_disable_stats=True,
                          x_disable_machine_info=True, x_save_requirements=False)


def log_media_enabled(args):
    from omegaconf import OmegaConf

    return bool(args.use_wandb and OmegaConf.select(args, "wandb.log_media", default=False))
