# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Public release changes: portable configuration, optional W&B and FID handling.

"""
"""
import random
import shutil
from einops import rearrange
from omegaconf import OmegaConf
from datasets.wds_dataloader import WebDataModuleFromConfig
import torch
from my_metrics import MyMetric
from utils.inference_utils import load_vae
from utils.security_utils import (log_media_enabled, reject_credentials,
                                 reject_credential_overrides, wandb_config, wandb_settings)

from utils.train_utils import (
    create_logger,
    get_latest_checkpoint,
    get_model,
    grad_clip,
    requires_grad,
    update_ema,
    wandb_runid_from_checkpoint,
)

import torch.distributed as dist
from copy import deepcopy
from time import time
import logging
import os
from tqdm import tqdm
import wandb
from transport import create_transport, Sampler
from utils.train_utils_args import rankzero_logging_info
import hydra
from hydra.core.hydra_config import HydraConfig
import accelerate
from wandb_utils import array2grid_pixel, get_max_ckpt_from_dir


def out2img(samples):
    return torch.clamp(127.5 * samples + 128.0, 0, 255).to(
        dtype=torch.uint8, device="cuda"
    )


def _grad_norm(param):
    if param is None or param.grad is None:
        return None
    return float(param.grad.detach().norm().item())


def collect_gradient_logging_metrics(raw_model):
    metrics = {}
    norm_f = getattr(raw_model, "norm_f", None)
    if norm_f is not None:
        weight_grad = _grad_norm(getattr(norm_f, "weight", None))
        if weight_grad is not None:
            metrics["grad/norm_f_weight"] = weight_grad
        bias_grad = _grad_norm(getattr(norm_f, "bias", None))
        if bias_grad is not None:
            metrics["grad/norm_f_bias"] = bias_grad
    router_sq_norm = 0.0
    router_max_norm = 0.0
    router_grad_count = 0
    router_param_count = 0
    router_missing_grad_count = 0
    for name, param in raw_model.named_parameters():
        if "router" not in name:
            continue
        router_param_count += 1
        grad_norm = _grad_norm(param)
        if grad_norm is None:
            router_missing_grad_count += 1
            continue
        router_grad_count += 1
        router_sq_norm += grad_norm * grad_norm
        router_max_norm = max(router_max_norm, grad_norm)
    if router_param_count > 0:
        metrics["router_grad/total_norm"] = router_sq_norm ** 0.5
        metrics["router_grad/max_param_norm"] = router_max_norm
        metrics["router_grad/param_count"] = float(router_param_count)
        metrics["router_grad/missing_fraction"] = (
            router_missing_grad_count / max(1, router_param_count)
        )
    return metrics


def update_note(args, accelerator, slurm_job_id):
    args.note = (
        "v5"
        + str(args.note)
        + f"_{args.data.name}"
        + f"_{args.model.name}"
        + f"_bs{args.data.batch_size}"
        + f"_wd{args.optim.wd}"
        + f"_{accelerator.state.num_processes}g"
        + f"_{slurm_job_id}"
    )

    return args.note


def has_text(args):
    if "celebamm" in args.data.name:
        return True
    elif "coco" in args.data.name:
        return True
    else:
        return False


def is_video(args):
    if hasattr(args.model.params, "video_frames"):
        if args.model.params.video_frames > 0:
            return True
        elif args.model.params.video_frames == 0:
            return False
        else:
            raise ValueError("video_frames must be >= 0")
    else:
        return False


def init_zs(args, device, in_channels, input_size):
    if is_video(args):
        _zs = torch.randn(
            args.data.sample_fid_bs,
            args.model.params.video_frames,
            in_channels,
            input_size,
            input_size,
            device=device,
        )
    else:
        _zs = torch.randn(
            args.data.sample_fid_bs,
            in_channels,
            input_size,
            input_size,
            device=device,
        )
    return _zs


#################################################################################
#                                  Training Loop                                #
#################################################################################


@hydra.main(config_path="config", config_name="default", version_base=None)
def main(args):
    reject_credentials(OmegaConf.to_container(args, resolve=True))
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
    from accelerate.utils import AutocastKwargs, DistributedDataParallelKwargs

    autocast_kwargs = AutocastKwargs(enabled=True)
    ddp_find_unused_parameters = getattr(
        args,
        "ddp_find_unused_parameters",
        getattr(
            args.model.params,
            "use_multiscale_fusion_head",
            False,
        ),
    )
    ddp_static_graph = getattr(args, "ddp_static_graph", False)
    ddp_kwargs = DistributedDataParallelKwargs(
        find_unused_parameters=bool(ddp_find_unused_parameters),
        static_graph=bool(ddp_static_graph),
    )
    # https://github.com/pytorch/pytorch/issues/40497#issuecomment-709846922
    # https://github.com/huggingface/accelerate/issues/2487#issuecomment-1969997224

    accelerator = accelerate.Accelerator(
        kwargs_handlers=[autocast_kwargs, ddp_kwargs],
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    device = accelerator.device
    accelerate.utils.set_seed(args.global_seed, device_specific=True)
    rank = accelerator.state.process_index
    logging.info(
        f"Starting rank={rank}, world_size={accelerator.state.num_processes}, accelerator.mixed_precision={accelerator.mixed_precision},device={device}."
    )
    is_multiprocess = True if accelerator.state.num_processes > 1 else False
    if accelerator.state.num_processes >= 4 * 8:
        args.data.sample_fid_n = min(args.data.sample_fid_n, 1_000)
        print(
            "decreasing sample_fid_n to 1_000 in node with >= 4*8 GPUs, an unknown bug from torchmetrics"
        )

    if args.data.sample_fid_bs > args.data.batch_size:
        args.data.sample_fid_bs = args.data.batch_size
        logging.info("Capping sample_fid_bs at training batch size %s", args.data.batch_size)
    _fid_eval_batch_nums = args.data.sample_fid_n // (
        args.data.sample_fid_bs * accelerator.state.num_processes
    )
    assert _fid_eval_batch_nums > 0, f"{_fid_eval_batch_nums} <= 0"
    sample_fid_start_step = int(
        OmegaConf.select(args, "data.sample_fid_start_step", default=0) or 0
    )

    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    logging.info(f"slurm_job_id: {slurm_job_id}")

    local_bs = args.data.batch_size

    train_steps = 0

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        logging.info(args)
        experiment_dir = HydraConfig.get().run.dir
        logging.info(f"Experiment directory created at {experiment_dir}")
        checkpoint_dir = (
            f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        )
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(rank, experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")

        if args.use_wandb:
            config_dict = wandb_config(args)
            config_dict = {
                **config_dict,
                "world_size": accelerator.state.num_processes,
                "local_batch_size": args.data.batch_size
                * accelerator.state.num_processes,
                "effective_batch_size": args.data.batch_size
                * accelerator.state.num_processes
                * args.gradient_accumulation_steps,
            }
            extra_wb_kwargs = dict()
            if args.ckpt is not None:
                runid = wandb_runid_from_checkpoint(args.ckpt)
                # Be permissive here: old checkpoints may have been logged under a
                # different/default entity, so strict resume can fail even though
                # model checkpoint resume is valid.
                extra_wb_kwargs["resume"] = "allow"
                extra_wb_kwargs["id"] = runid
            wandb_tags = os.environ.get("WANDB_TAGS", "").strip()
            if wandb_tags:
                extra_wb_kwargs["tags"] = [
                    tag.strip() for tag in wandb_tags.split(",") if tag.strip()
                ]
            args.note = update_note(
                args=args, accelerator=accelerator, slurm_job_id="local"
            )
            wandb_entity = getattr(args.wandb, "entity", None)
            # W&B reads WANDB_API_KEY or the user's existing login. Credentials
            # are never stored in Hydra configuration or checkpoint args.
            wandb.init(
                entity=wandb_entity,
                project=args.wandb.project,
                name=args.note,
                config=config_dict,
                dir=experiment_dir,
                mode="online",
                settings=wandb_settings(),
                **extra_wb_kwargs,
            )
            run_entity = getattr(wandb.run, "entity", None) or wandb_entity
            wandb_project_url = (
                f"https://wandb.ai/{run_entity}/{wandb.run.project}/runs/{wandb.run.id}"
            )
            wandb_sync_command = (
                f"wandb sync {experiment_dir}/wandb/latest-run --append"
            )
    else:
        logger = create_logger(rank)

    best_fid = 666

    model, in_channels, input_size = get_model(args, device)
    raw_model = model
    if accelerator.is_main_process and hasattr(model, "hierarchy_stage_layout"):
        logger.info(
            f"hierarchical_context={getattr(model, 'hierarchical_context', False)}, "
            f"window={getattr(model, 'hierarchy_window_size', None)}, "
            f"stride={getattr(model, 'hierarchy_stride', None)}, "
            f"compress={getattr(model, 'context_compress_type', None)}, "
            f"stage_depth={getattr(model, 'hierarchy_stage_depth', None)}, "
            f"allow_partial={getattr(model, 'hierarchy_allow_partial', None)}, "
            f"output_mode={getattr(model, 'hierarchical_output_mode', None)}, "
            f"final_resolution={getattr(model, 'hierarchy_final_resolution', None)}, "
            f"stage_layout={getattr(model, 'hierarchy_stage_layout', None)}"
        )

    ema_model = deepcopy(model).to(device)
    requires_grad(ema_model, False)

    # Setup optimizer (we used default Adam betas=(0.9, 0.999) and a constant learning rate of 1e-4 in our paper):
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.optim.lr, weight_decay=args.optim.wd
    )

    transport = create_transport(
        path_type=args.train.path_type,
        prediction=args.train.prediction,
        loss_weight=args.train.loss_weight,
        train_eps=args.train.train_eps,
        sample_eps=args.train.sample_eps,
    )  # default: velocity;
    transport_sampler = Sampler(transport)
    if args.is_latent:
        vae_source = OmegaConf.select(args, "vae_source")
        if vae_source is None and not has_text(args) and args.vae != "ema":
            vae_source = f"stabilityai/sd-vae-ft-{args.vae}"
        vae = load_vae(has_text(args), device, vae_source,
                       bool(OmegaConf.select(args, "local_files_only", default=False)))
    _param_amount = sum(p.numel() for p in model.parameters())

    logger.info(f"#parameters: {sum(p.numel() for p in model.parameters()):,}")

    datamod = WebDataModuleFromConfig(**args.data)
    facehq_latent_only = bool(
        args.use_latent
        and "facehq" in str(args.data.name)
        and getattr(args.data, "latent_only", False)
    )
    train_loader_include_images = not (
        args.use_latent and "facehq" in str(args.data.name)
    )
    loader = datamod.train_dataloader(include_images=train_loader_include_images)
    real_img_loader = datamod.train_dataloader(include_images=not facehq_latent_only)

    loader, real_img_loader, opt, model = accelerator.prepare(
        loader, real_img_loader, opt, model
    )
    raw_model = accelerator.unwrap_model(model)
    # DDP broadcasts rank-zero model state during prepare(). Initialize EMA
    # afterwards so device-specific construction seeds cannot leave each
    # rank with a different EMA starting point. Resume loads below replace it.
    ema_model.load_state_dict(raw_model.state_dict(), strict=True)

    final_layer = getattr(raw_model, "final_layer", None)
    if final_layer is not None and getattr(final_layer, "linear", None) is not None:
        print("dtype:", final_layer.linear.weight.dtype)
    else:
        print("dtype: final_layer.linear not available")
    if args.ckpt is not None:
        args.ckpt = get_max_ckpt_from_dir(args.ckpt)

    if args.ckpt is not None:  # before accelerate.wrap()
        ckpt_path = args.ckpt
        # New release training checkpoints contain tensors and plain containers.
        # Legacy pickle objects are never implicitly allowlisted on resume.
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model_state_dict = state_dict["model"]
        if any(k.startswith("module.") for k in model_state_dict.keys()):
            model_state_dict = {
                k.removeprefix("module."): v for k, v in model_state_dict.items()
            }
        allow_aux_4x4_missing = bool(
            getattr(args.model.params, "use_aux_4x4_context", False)
        )

        def load_state_allowing_aux_4x4_missing(module, weights, label):
            if not allow_aux_4x4_missing:
                module.load_state_dict(weights)
                return
            incompatible = module.load_state_dict(weights, strict=False)
            unexpected = list(incompatible.unexpected_keys)
            disallowed_missing = [
                key
                for key in incompatible.missing_keys
                if not key.startswith("aux_4x4_context_adapter.")
            ]
            if unexpected or disallowed_missing:
                raise RuntimeError(
                    f"Unexpected {label} checkpoint keys: {unexpected}; "
                    f"non-aux missing keys: {disallowed_missing}"
                )
            if incompatible.missing_keys:
                logging.warning(
                    "Loaded %s with newly initialized aux_4x4_context parameters: %s",
                    label,
                    incompatible.missing_keys,
                )

        load_state_allowing_aux_4x4_missing(raw_model, model_state_dict, "model")
        model = model.to(device)
        load_state_allowing_aux_4x4_missing(ema_model, state_dict["ema"], "ema")
        ema_model = ema_model.to(device)
        try:
            opt.load_state_dict(state_dict["opt"])
        except ValueError as exc:
            logging.warning(
                "Skipping optimizer state load due to parameter mismatch. "
                "This is expected when resuming from a checkpoint created before "
                "the fusion/output-head refactor. Details: %s",
                exc,
            )

        logging.info("overriding args with checkpoint args")
        logging.info(args)
        train_steps = state_dict["train_steps"]
        best_fid = state_dict["best_fid"]
        logging.info(f"Loaded checkpoint from {ckpt_path}, train_steps={train_steps}")
        if rank == 0:
            shutil.copy(ckpt_path, checkpoint_dir)

    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema_model.eval()  # EMA model should always be in eval mode

    log_steps = 0
    running_loss = 0
    running_grad_metrics = {}
    running_grad_metric_counts = {}
    start_time = time()

    sample_vis_n = args.data.sample_vis_n

    zs = torch.randn(sample_vis_n, in_channels, input_size, input_size, device=device)
    rankzero_logging_info(rank, f"zs shape: {zs.shape}")

    model_fn = getattr(ema_model, "forward_transport", ema_model.forward)

    def get_data_generator():
        _init = train_steps
        while True:
            for data in tqdm(
                loader,
                disable=not accelerator.is_main_process,
                initial=_init,
                desc="train_steps",
            ):
                if args.use_latent:
                    if has_text(args):
                        _cap_feats = data["caption_feature"]
                        B, N, T, C = _cap_feats.shape  # each image has N captions
                        yield data["img_feature"].to(device), _cap_feats[
                            :, random.randint(0, N - 1)
                        ].to(device)
                    elif "facehq" in str(args.data.name):
                        yield data["latent"].to(device), None
                    elif "ucf101" in str(args.data.name):
                        yield data["frame_feature256"].to(device), data["cls_id"].to(
                            device
                        )
                    elif "celebav" in str(args.data.name):
                        _start = random.randint(
                            0,
                            data["frame_feature256"].shape[1]
                            - args.model.params.video_frames
                            - 1,
                        )
                        _video = data["frame_feature256"][
                            :, _start : _start + args.model.params.video_frames
                        ].to(device)
                        yield _video, None
                    else:
                        raise NotImplementedError(
                            f"latent data not supported, args.data.name={args.data.name}"
                        )
                else:
                    yield data["image"].to(device), None

    def get_real_img_generator():  # [0,255]
        while True:
            for data in tqdm(
                real_img_loader,
                disable=not accelerator.is_main_process,
                initial=0,
                desc="generate_real_img",
            ):
                if has_text(args):
                    yield out2img(data["image"]).to(device)
                elif "facehq" in str(args.data.name):
                    if facehq_latent_only:
                        with torch.no_grad():
                            image = vae.decode(data["latent"].to(device)).sample
                        yield out2img(image).to(device)
                    else:
                        yield out2img(data["image"]).to(device)
                elif "ucf101" in str(args.data.name):
                    _video = data["frame_feature256"].to(device)
                    if args.is_latent:
                        with torch.no_grad():
                            _video = torch.stack(
                                [
                                    vae.decode(_video[:, _v]).sample
                                    for _v in range(_video.shape[1])
                                ],
                                dim=1,
                            )
                    yield out2img(_video)
                elif "celebav" in str(args.data.name):
                    _start = random.randint(
                        0,
                        data["frame_feature256"].shape[1]
                        - args.model.params.video_frames
                        - 1,
                    )
                    _video = data["frame_feature256"][
                        :, _start : _start + args.model.params.video_frames
                    ].to(device)
                    if args.is_latent:
                        with torch.no_grad():
                            _video = torch.stack(
                                [
                                    vae.decode(_video[:, _v]).sample
                                    for _v in range(_video.shape[1])
                                ],
                                dim=1,
                            )
                    yield out2img(_video)

                else:
                    raise NotImplementedError("latent data not supported")

    def get_cap_generator():
        while True:
            for data in tqdm(
                loader,
                disable=not accelerator.is_main_process,
                initial=0,
                desc="generate_captions",
            ):
                if has_text(args):
                    _cap_feats, _cap = (
                        data["caption_feature"].to(device),
                        data["caption"],
                    )
                    B, N, T, C = _cap_feats.shape  # each image has N captions
                    _p = random.randint(0, N - 1)
                    yield _cap_feats[:, _p], [_cap[i][_p] for i in range(len(_cap))]
                else:
                    raise NotImplementedError("current dataset doesnt have captions")

    train_dg = get_data_generator()
    real_img_dg = get_real_img_generator()
    cap_dg = get_cap_generator()

    my_metric_kwargs = dict()
    if is_video(args):
        my_metric_kwargs = dict(
            choices=["fid", "fvd"], video_frame=args.model.params.video_frames
        )
    else:
        my_metric_kwargs = dict(choices=list(OmegaConf.select(args, "metrics", default=["fid"])))
    my_metric = MyMetric(**my_metric_kwargs)

    if True:
        gt_recovered = next(real_img_dg)
        gt_recovered = accelerator.gather(gt_recovered.contiguous())
        if accelerator.is_main_process and log_media_enabled(args):
            if is_video(args):
                wandb_dict = {
                    "vis/gt_recovered": wandb.Video(
                        gt_recovered[:100].detach().cpu().numpy(), fps=1
                    )
                }
            else:
                wandb_dict = {
                    "vis/gt_recovered": wandb.Image(
                        array2grid_pixel(gt_recovered[:100])
                    )
                }
            wandb.log(wandb_dict)
            logging.info(wandb_project_url + "\n" + wandb_sync_command)

    while train_steps < args.data.train_steps:
        x, y = next(train_dg)

        x_img = x
        if args.is_latent:
            if args.use_latent:
                x = x.mul_(0.18215)
            else:
                with torch.no_grad():
                    x = vae.encode(x).latent_dist.sample().mul_(0.18215)

        model_kwargs = dict(y=y)
        before_forward = torch.cuda.memory_allocated(device)

        with accelerator.accumulate(model):
            loss_dict = transport.training_losses(model, x, model_kwargs)
            loss = loss_dict["loss"].mean()
            training_aux_loss_fn = getattr(raw_model, "get_training_aux_loss", None)
            if training_aux_loss_fn is not None:
                training_aux_loss = training_aux_loss_fn()
                if training_aux_loss is not None:
                    loss = loss + training_aux_loss.to(dtype=loss.dtype)
            after_forward = torch.cuda.memory_allocated(device)
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                grad_logging_metrics = collect_gradient_logging_metrics(raw_model)
                for key, value in grad_logging_metrics.items():
                    running_grad_metrics[key] = running_grad_metrics.get(key, 0.0) + value
                    running_grad_metric_counts[key] = (
                        running_grad_metric_counts.get(key, 0) + 1
                    )
                grad_clip(opt, model, max_grad_norm=args.max_grad_norm)
            opt.step()
            opt.zero_grad()

        after_backward = torch.cuda.memory_allocated(device)
        running_loss += loss.item()

        if not accelerator.sync_gradients:
            continue

        update_ema(ema_model, raw_model, decay=args.ema_rate)
        log_steps += 1
        train_steps += 1
        if train_steps % args.log_every == 0:
            # Measure training speed:
            torch.cuda.synchronize()
            end_time = time()
            steps_per_sec = log_steps / (end_time - start_time)
            # Reduce loss history over all processes:
            avg_loss = torch.tensor(running_loss / log_steps, device=device)
            if is_multiprocess:
                dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
            avg_loss = avg_loss.item() / accelerator.state.num_processes
            if accelerator.is_main_process:
                logging.info(
                    f"(step={train_steps:07d}/{args.data.train_steps}), Best_FID: {best_fid}, Train Loss: {avg_loss:.4f}, BS-1GPU: {len(x_img)} Train Steps/Sec: {steps_per_sec:.2f}, slurm_job_id: {slurm_job_id}, GPU Mem: {after_backward}, {experiment_dir}"
                )
                if args.use_wandb:
                    logging.info(wandb_sync_command)
                latest_checkpoint = get_latest_checkpoint(checkpoint_dir)
                logging.info(latest_checkpoint)
                if args.use_wandb:
                    logging.info(wandb_project_url)

                if args.use_wandb:
                    wandb_dict = {
                        "train_loss": avg_loss,
                        "train_steps_per_sec": steps_per_sec,
                        "best_fid": best_fid,
                        "bs_1gpu": len(x_img),
                        "param_amount": _param_amount,
                        "gpu_mem_before_forward": before_forward,
                        "gpu_mem_after_forward": after_forward,
                        "gpu_mem_after_backward": after_backward,
                    }
                    if hasattr(raw_model, "get_hierarchy_logging_metrics"):
                        wandb_dict.update(raw_model.get_hierarchy_logging_metrics())
                        wandb_dict["hierarchy/scan_type"] = getattr(
                            raw_model, "scan_type", "unknown"
                        )
                        wandb_dict["hierarchy/context_compress_type"] = getattr(
                            raw_model, "context_compress_type", "unknown"
                        )
                        wandb_dict["hierarchy/output_mode"] = getattr(
                            raw_model, "hierarchical_output_mode", "unknown"
                        )
                        wandb_dict["hierarchy/stage_depth"] = getattr(
                            raw_model, "hierarchy_stage_depth", -1
                        )
                        wandb_dict["fusion/enabled"] = getattr(
                            raw_model, "use_multiscale_fusion_head", False
                        )
                        wandb_dict["fusion/mode"] = getattr(
                            raw_model, "fusion_mode", "disabled"
                        )
                        wandb_dict["fusion/selected_stages"] = ",".join(
                            str(v)
                            for v in getattr(raw_model, "fusion_selected_stages", [])
                        )
                        wandb_dict["fusion/gate_type"] = getattr(
                            raw_model, "fusion_gate_type", "unknown"
                        )
                        wandb_dict["fusion/pos_embed_type"] = getattr(
                            raw_model, "fusion_pos_embed_type", "unknown"
                        )
                        wandb_dict["fusion/prediction_head_type"] = getattr(
                            raw_model, "fusion_prediction_head_type", "unknown"
                        )
                    for key, total in running_grad_metrics.items():
                        count = running_grad_metric_counts.get(key, 0)
                        if count > 0:
                            wandb_dict[key] = total / count
                    wandb.log(
                        wandb_dict,
                        step=train_steps,
                    )
            # Reset monitoring variables:
            running_loss = 0
            log_steps = 0
            running_grad_metrics = {}
            running_grad_metric_counts = {}
            start_time = time()

        if train_steps % args.ckpt_every == 0 and train_steps > 0:
            if accelerator.is_main_process:
                checkpoint = {
                    "model": raw_model.state_dict(),
                    "ema": ema_model.state_dict(),
                    "opt": opt.state_dict(),
                    "args": OmegaConf.to_container(args, resolve=True),
                    "train_steps": train_steps,
                    "best_fid": best_fid,
                }
                checkpoint_path = f"{checkpoint_dir}/{train_steps:07d}.pt"
                torch.save(checkpoint, checkpoint_path)
                logging.info(f"Saved checkpoint to {checkpoint_path}")
            accelerator.wait_for_everyone()

        if (
            my_metric.fid is not None
            and train_steps % args.data.sample_fid_every == 0
            and train_steps > 0
            and train_steps >= sample_fid_start_step
        ):
            with torch.no_grad():  # very important
                torch.cuda.empty_cache()
                my_metric.reset()
                ##########
                logging.info("Generating real_img_4_fid...")
                if is_video(args):
                    for _ in range(args.data.sample_fid_n // local_bs):
                        _d = next(real_img_dg)
                        # for _ in range(_d.shape[1]):
                        _d = rearrange(_d, "b t c h w -> (b t) c h w")
                        my_metric.update_real(_d)

                else:
                    # Match the globally generated count, including a partial
                    # final real batch. Torchmetrics synchronizes local states.
                    real_remaining = _fid_eval_batch_nums * args.data.sample_fid_bs
                    while real_remaining:
                        real_batch = next(real_img_dg)[:real_remaining]
                        my_metric.update_real(real_batch)
                        real_remaining -= len(real_batch)
                real_img_4_fid = next(real_img_dg)
                print(f"real_img_4_fid: {my_metric.fid.real_features_num_samples}")
                ########
                logger.info(
                    f"Generating EMA samples, batch size_gpu = {args.data.sample_fid_bs}..."
                )
                sample_fn = transport_sampler.sample_ode()  # default to ode sampling

                vis_wandb_sample = None
                for _b_id in tqdm(
                    range(_fid_eval_batch_nums),
                    desc="sampling FID on the fly",
                    total=_fid_eval_batch_nums,
                ):
                    _zs = init_zs(args, device, in_channels, input_size)
                    if has_text(args):
                        ys, sam_caps = next(cap_dg)
                        ys, sam_caps = ys[: len(_zs)], sam_caps[: len(_zs)]
                        assert len(ys) == len(_zs), f"{len(ys)} != {len(_zs)}"
                        sample_model_kwargs = dict(y=ys.to(device))
                    elif "ucf101" in str(args.data.name):
                        ys = next(train_dg)[1][: len(_zs)]
                        sample_model_kwargs = dict(y=ys.to(device))
                    else:
                        sample_model_kwargs = dict()
                    samples = sample_fn(_zs, model_fn, **sample_model_kwargs)[-1]

                    accelerator.wait_for_everyone()

                    if args.is_latent:
                        with torch.no_grad():
                            if is_video(args):
                                samples = torch.stack(
                                    [
                                        vae.decode(samples[_] / 0.18215).sample
                                        for _ in range(samples.shape[0])
                                    ],
                                    dim=1,
                                )
                            else:
                                samples = vae.decode(samples / 0.18215).sample

                            samples = out2img(samples)

                    out_sample_global = accelerator.gather(samples.contiguous())
                    if _b_id == 0:
                        vis_wandb_sample = out_sample_global
                        if has_text(args):
                            vis_sample_t2i_cap = sam_caps
                            vis_sample_t2i_img = samples.contiguous()
                    if is_video(args):
                        my_metric.update_fake(
                            rearrange(
                                out_sample_global,
                                "b t c h w -> (b t) c h w",
                            )
                        )
                    else:
                        # The gathered tensor is for visualization. Accumulating
                        # it on every rank would duplicate the FID statistics.
                        my_metric.update_fake(samples)
                    del out_sample_global, samples, _zs
                    torch.cuda.empty_cache()

                ###
                _metric_dict = my_metric.compute()
                fid = _metric_dict["fid"]
                _metric_dict = {f"eval/{k}": v for k, v in _metric_dict.items()}
                best_fid = min(fid, best_fid)

                if accelerator.is_main_process:
                    logger.info(f"FID: {fid}, best_fid: {best_fid}, "
                                f"real: {_metric_dict['eval/num_real']}, "
                                f"fake: {_metric_dict['eval/num_fake']}")
                    if args.use_wandb:
                        wandb_dict = {
                            # "best_fid": best_fid,
                            f"best_fid{_metric_dict['eval/num_fake']}": best_fid,
                            "real_num": _metric_dict["eval/num_real"],
                            "fake_num": _metric_dict["eval/num_fake"],
                        }
                        wandb_dict.update(_metric_dict)

                        if log_media_enabled(args) and is_video(args):
                            wandb_dict.update(
                                {
                                    "vis/gt": wandb.Video(
                                        real_img_4_fid[:100].detach().cpu().numpy(),
                                        fps=1,
                                    ),
                                    "vis/sample": wandb.Video(
                                        vis_wandb_sample[:100].detach().cpu().numpy(),
                                        fps=1,
                                    ),
                                }
                            )
                        elif log_media_enabled(args):
                            wandb_dict.update(
                                {
                                    "vis/gt": wandb.Image(
                                        array2grid_pixel(real_img_4_fid[:100])
                                    ),
                                    "vis/sample": wandb.Image(
                                        array2grid_pixel(vis_wandb_sample[:100])
                                    ),
                                }
                            )

                        if log_media_enabled(args) and has_text(args):
                            wandb_dict["vis/sample_captions"] = [
                                wandb.Image(
                                    vis_sample_t2i_img[_], caption=vis_sample_t2i_cap[_]
                                )
                                for _ in range(len(vis_sample_t2i_cap))
                            ]

                        wandb.log(
                            wandb_dict,
                            step=train_steps,
                        )
                rankzero_logging_info(rank, "Generating EMA samples done.")
                torch.cuda.empty_cache()

    model.eval()

    logger.info("Done!")


if __name__ == "__main__":
    import sys
    reject_credential_overrides(sys.argv[1:])
    main()
