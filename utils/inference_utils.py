"""Dataset-specific VAE/text components and the common diffusion sampler."""

from pathlib import Path

import torch
from diffusers.models import AutoencoderKL
from transformers import CLIPTextModel, CLIPTokenizer

from transport import Sampler, create_transport

SD15 = "runwayml/stable-diffusion-v1-5"
SD15_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
CELEB_VAE = "stabilityai/sd-vae-ft-ema"
CELEB_VAE_REVISION = "f04b2c4b98319346dad8c65879f680b1997b204a"


def load_vae(text_conditioned, device, source=None, local_files_only=False):
    source = source or (SD15 if text_conditioned else CELEB_VAE)
    options = {"local_files_only": local_files_only, "torch_dtype": torch.float32}
    if text_conditioned and not (Path(source) / "config.json").is_file():
        options["subfolder"] = "vae"
    if source in (SD15, CELEB_VAE):
        options["revision"] = SD15_REVISION if source == SD15 else CELEB_VAE_REVISION
    return AutoencoderKL.from_pretrained(source, **options).to(device).eval().requires_grad_(False)


def load_text_encoder(device, source=None, local_files_only=False):
    source = source or SD15
    options = {"local_files_only": local_files_only}
    if source == SD15:
        options["revision"] = SD15_REVISION
    tokenizer = CLIPTokenizer.from_pretrained(source, subfolder="tokenizer", **options)
    encoder = CLIPTextModel.from_pretrained(source, subfolder="text_encoder",
                                          torch_dtype=torch.float32, **options)
    return tokenizer, encoder.to(device).eval().requires_grad_(False)


def encode_prompts(prompts, tokenizer, encoder, device):
    tokens = tokenizer(prompts, truncation=True, max_length=tokenizer.model_max_length,
                       padding="max_length", return_tensors="pt")
    kwargs = {"input_ids": tokens.input_ids.to(device)}
    if getattr(encoder.config, "use_attention_mask", False):
        kwargs["attention_mask"] = tokens.attention_mask.to(device)
    return encoder(**kwargs).last_hidden_state


def make_sampler(args, steps=None, atol=None, rtol=None):
    train = args.train
    transport = create_transport(train.path_type, train.prediction, train.loss_weight,
                                 train.train_eps, train.sample_eps)
    return Sampler(transport).sample_ode(
        sampling_method=args.ode.sampling_method,
        num_steps=steps or args.ode.num_sampling_steps,
        atol=atol if atol is not None else args.ode.atol,
        rtol=rtol if rtol is not None else args.ode.rtol,
    )


def pixels_from_latents(latents, vae):
    decoded = vae.decode(latents.float() / 0.18215).sample.float()
    return (127.5 * decoded + 128.0).clamp(0, 255).byte()


def disable_runtime_stats(model):
    for module in model.modules():
        if hasattr(module, "collect_runtime_stats"):
            module.collect_runtime_stats = False
