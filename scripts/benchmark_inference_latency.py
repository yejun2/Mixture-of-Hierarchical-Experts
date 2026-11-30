#!/usr/bin/env python3
"""Research benchmark with public EMA loading and BF16 batch-one defaults."""

import argparse
import contextlib
import json
import statistics
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn as nn
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_zigma import selective_scan_flop_jit
from model_hierarchy_hybrid import tokens_to_map
from moh_cuda import BF16Batch1Inference, install_encoder_depth_batch1_cuda_graphs
from moh_cuda.dynamic_decoder import run_static_dynamic_decoder_route
from transport import Sampler, create_transport
from utils.train_utils import get_model, requires_grad
from utils.checkpoint_utils import load_model_from_checkpoint


def percentile(values, q):
    if not values:
        return 0.0
    sorted_values = sorted(values)
    idx = (len(sorted_values) - 1) * (q / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = idx - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def autocast_context(device, amp):
    if device.type != "cuda" or amp == "none":
        return contextlib.nullcontext()
    dtype = torch.float16 if amp == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def parse_optional_bool(value):
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value!r}")


def make_dummy_inputs(batch_size, in_channels, input_size, device):
    x = torch.randn(batch_size, in_channels, input_size, input_size, device=device)
    t = torch.rand(batch_size, device=device)
    return x, t, None


class ForwardWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.model_fn = getattr(model, "forward_transport", model.forward)

    def forward(self, x, t):
        return self.model_fn(x, t, y=None)


def parameter_summary(model):
    params = sum(p.numel() for p in model.parameters())
    buffers = sum(b.numel() for b in model.buffers())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return {
        "params": params,
        "buffers": buffers,
        "param_bytes": param_bytes,
        "buffer_bytes": buffer_bytes,
        "param_mb": param_bytes / (1024.0**2),
        "buffer_mb": buffer_bytes / (1024.0**2),
    }


def cuda_memory_snapshot(device):
    if device.type != "cuda":
        return {}
    return {
        "cuda_allocated_mb": torch.cuda.memory_allocated(device) / (1024.0**2),
        "cuda_reserved_mb": torch.cuda.memory_reserved(device) / (1024.0**2),
        "cuda_max_allocated_mb": torch.cuda.max_memory_allocated(device) / (1024.0**2),
        "cuda_max_reserved_mb": torch.cuda.max_memory_reserved(device) / (1024.0**2),
    }


def set_mamba_fast_path(model, enabled):
    return set_module_attr(model, "use_fast_path", enabled)


def set_module_attr(model, attr_name, value):
    previous = []
    for module in model.modules():
        if hasattr(module, attr_name):
            previous.append((module, attr_name, getattr(module, attr_name)))
            setattr(module, attr_name, value)
    return previous


def restore_module_attr(previous):
    for module, attr_name, value in previous:
        setattr(module, attr_name, value)


def set_runtime_stats(model, enabled):
    previous = []
    for module in model.modules():
        previous.append((module, "collect_runtime_stats", getattr(module, "collect_runtime_stats", None)))
        setattr(module, "collect_runtime_stats", bool(enabled))
    return previous


def torch_rms_norm_forward(self, x, residual=None, prenorm=False, residual_in_fp32=False):
    if residual is not None:
        x = x + residual
    residual_out = x.to(torch.float32) if residual_in_fp32 else x
    variance = x.float().pow(2).mean(dim=-1, keepdim=True)
    y = x * torch.rsqrt(variance + self.eps).to(dtype=x.dtype)
    y = y * self.weight
    if self.bias is not None:
        y = y + self.bias
    if prenorm:
        return y, residual_out
    return y


def patch_rms_norm_forward(model):
    previous = []
    for module in model.modules():
        if module.__class__.__name__ == "RMSNorm" and hasattr(module, "weight"):
            previous.append((module, module.forward))
            module.forward = types.MethodType(torch_rms_norm_forward, module)
    return previous


def restore_module_forward(previous):
    for module, forward in previous:
        module.forward = forward


def causal_conv1d_flop_jit(inputs, outputs):
    batch, dim, seqlen = inputs[0].type().sizes()
    _, width = inputs[1].type().sizes()
    flops = batch * dim * seqlen * width
    if len(inputs) > 2 and inputs[2].type().sizes() is not None:
        flops += batch * dim * seqlen
    return flops


@torch.inference_mode()
def measure_forward_flops(model, batch_size, in_channels, input_size, device):
    from fvcore.nn import flop_count

    x, t, _ = make_dummy_inputs(batch_size, in_channels, input_size, device)
    wrapper = ForwardWrapper(model).eval()
    supported_ops = {
        "aten::silu": None,
        "aten::neg": None,
        "aten::exp": None,
        "aten::flip": None,
        "prim::PythonOp.SelectiveScanFn": selective_scan_flop_jit,
        "prim::PythonOp.CausalConv1dFn": causal_conv1d_flop_jit,
    }
    previous_fast_path = set_mamba_fast_path(model, False)
    previous_fused_norm = set_module_attr(model, "fused_add_norm", False)
    previous_rms_norm = patch_rms_norm_forward(model)
    try:
        gflops_by_op, unsupported = flop_count(
            model=wrapper,
            inputs=(x, t),
            supported_ops=supported_ops,
        )
    finally:
        restore_module_forward(previous_rms_norm)
        restore_module_attr(previous_fused_norm)
        restore_module_attr(previous_fast_path)
    total_gflops = float(sum(gflops_by_op.values()))
    return {
        "forward_gflops": total_gflops,
        "forward_flops": total_gflops * 1e9,
        "forward_gflops_by_op": dict(gflops_by_op),
        "flops_unsupported_ops": dict(unsupported),
    }


def make_sample_fn(args, mode, num_steps):
    transport = create_transport(
        args.train.path_type,
        args.train.prediction,
        args.train.loss_weight,
        args.train.train_eps,
        args.train.sample_eps,
    )
    sampler = Sampler(transport)
    mode = mode.upper()
    if mode == "ODE":
        sampling_method = OmegaConf.select(args, "ode.sampling_method", default="dopri5")
        atol = OmegaConf.select(args, "ode.atol", default=1e-6)
        rtol = OmegaConf.select(args, "ode.rtol", default=1e-3)
        reverse = OmegaConf.select(args, "ode.reverse", default=False)
        return sampler.sample_ode(
            sampling_method=sampling_method,
            num_steps=num_steps,
            atol=atol,
            rtol=rtol,
            reverse=reverse,
        )
    if mode == "SDE":
        return sampler.sample_sde(
            sampling_method=OmegaConf.select(args, "sde.sampling_method", default="Euler"),
            diffusion_form=OmegaConf.select(args, "sde.diffusion_form", default="sigma"),
            diffusion_norm=OmegaConf.select(args, "sde.diffusion_norm", default=1.0),
            last_step=OmegaConf.select(args, "sde.last_step", default="Mean"),
            last_step_size=OmegaConf.select(args, "sde.last_step_size", default=0.04),
            num_steps=num_steps,
        )
    raise ValueError(f"Unknown sampling mode: {mode}")


@torch.inference_mode()
def benchmark_forward(model, batch_size, in_channels, input_size, device, warmup, iters, amp, model_fn=None):
    x, t, y = make_dummy_inputs(batch_size, in_channels, input_size, device)
    if model_fn is None:
        model_fn = getattr(model, "forward_transport", model.forward)

    for _ in range(warmup):
        with autocast_context(device, amp):
            _ = model_fn(x, t, y=y)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    memory_start = cuda_memory_snapshot(device)

    latencies_ms = []
    for _ in range(iters):
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with autocast_context(device, amp):
                _ = model_fn(x, t, y=y)
            end.record()
            torch.cuda.synchronize()
            latencies_ms.append(start.elapsed_time(end))
        else:
            start_time = time.perf_counter()
            _ = model_fn(x, t, y=y)
            latencies_ms.append((time.perf_counter() - start_time) * 1000.0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    memory_end = cuda_memory_snapshot(device)
    if memory_start and memory_end:
        memory_end["cuda_forward_extra_peak_allocated_mb"] = (
            memory_end["cuda_max_allocated_mb"] - memory_start["cuda_allocated_mb"]
        )
        memory_end["cuda_forward_extra_peak_reserved_mb"] = (
            memory_end["cuda_max_reserved_mb"] - memory_start["cuda_reserved_mb"]
        )
    return latencies_ms, memory_start, memory_end


@torch.inference_mode()
def prepare_dynamic_decoder_inputs(model, hidden_states, t, y):
    hidden_states = model.x_embedder(hidden_states)
    c, y, _timestep_condition, raw_text = model._get_condition(hidden_states, t, y)
    decoder_text = raw_text if model.has_text else y
    controller_scale_prior = None
    if model.integrated_router_controller is not None:
        controller_scale_prior = model.integrated_router_controller.compute_scale_prior(c)

    if model.pos_embed is not None:
        hidden_states = hidden_states + model.pos_embed

    routing_context_map = tokens_to_map(hidden_states, model.hierarchy_input_size)
    initial_map = model.highres_local_stem(routing_context_map)

    upfront_encoder_plan = None
    if (
        getattr(model, "use_upfront_encoder_routing_plan", False)
        and model.integrated_router_controller is not None
        and controller_scale_prior is not None
    ):
        compression_specs = [
            (layout["output_resolution"][0], model.hierarchy_stage_depth)
            for layout in model.hierarchy_stage_layout
        ]
        encoder_depth_specs = [
            (model.patch_side_len, model.highres_stage_depth),
            *[
                (layout["output_resolution"][0], model.hierarchy_stage_depth)
                for layout in model.hierarchy_stage_layout
                if layout["output_resolution"][0] > model.fusion_anchor_resolution
            ],
            (model.fusion_anchor_resolution, model.bottleneck_stage_depth),
        ]
        upfront_encoder_plan = (
            model.integrated_router_controller.compute_upfront_encoder_routing_plan(
                c,
                controller_scale_prior,
                compression_specs,
                encoder_depth_specs,
                cmr_to_edr_scale=getattr(
                    model,
                    "upfront_encoder_routing_cmr_to_edr_scale",
                    0.0,
                ),
                context_map=routing_context_map,
            )
        )

    highres_map, _ = model._apply_encoder_processor(
        model.highres_processor,
        initial_map,
        c,
        y,
        model.patch_side_len,
        model.highres_stage_depth,
        controller_scale_prior,
        t=t,
        upfront_encoder_depth=(
            None
            if upfront_encoder_plan is None
            else upfront_encoder_plan["encoder_depth"].get(model.patch_side_len)
        ),
    )
    skip_maps = {model.patch_side_len: highres_map}

    current_map = highres_map
    for layout, downsampler in zip(model.hierarchy_stage_layout, model.downsamplers):
        out_resolution = layout["output_resolution"][0]
        current_map, _ = model._apply_hierarchy_downsampler(
            downsampler,
            current_map,
            c,
            out_resolution,
            controller_scale_prior,
            upfront_compression=(
                None
                if upfront_encoder_plan is None
                else upfront_encoder_plan["compression"].get(out_resolution)
            ),
        )
        if out_resolution > model.fusion_anchor_resolution:
            current_map, _ = model._apply_encoder_processor(
                model.encoder_processors[str(out_resolution)],
                current_map,
                c,
                y,
                out_resolution,
                model.hierarchy_stage_depth,
                controller_scale_prior,
                t=t,
                upfront_encoder_depth=(
                    None
                    if upfront_encoder_plan is None
                    else upfront_encoder_plan["encoder_depth"].get(out_resolution)
                ),
            )
            if out_resolution in model.required_skip_resolutions:
                skip_maps[out_resolution] = current_map
        else:
            current_map, _ = model._apply_encoder_processor(
                model.bottleneck_processor,
                current_map,
                c,
                y,
                out_resolution,
                model.bottleneck_stage_depth,
                controller_scale_prior,
                t=t,
                upfront_encoder_depth=(
                    None
                    if upfront_encoder_plan is None
                    else upfront_encoder_plan["encoder_depth"].get(out_resolution)
                ),
            )

    bottleneck_map = current_map
    skip_maps[model.fusion_anchor_resolution] = bottleneck_map
    if model.integrated_router_controller is not None:
        stage_router_weights, _ = model.integrated_router_controller.compute_stage_weights(
            c,
            skip_maps,
            controller_scale_prior,
        )
    elif model.stage_contribution_router is not None:
        stage_router_weights, _ = model.stage_contribution_router(c, skip_maps)
    else:
        stage_router_weights = {}
    return {
        "bottleneck_map": bottleneck_map,
        "skip_maps": skip_maps,
        "condition": c,
        "decoder_text": decoder_text,
        "stage_router_weights": stage_router_weights,
    }


@torch.inference_mode()
def select_dynamic_bottleneck_route_batch1(model, decoder_inputs):
    route, _selected_masks, _selected_count = (
        model._select_dynamic_bottleneck_resolution_batch1(
            decoder_inputs["stage_router_weights"],
            decoder_inputs["bottleneck_map"].device,
        )
    )
    return int(route)


def clone_decoder_inputs(decoder_inputs):
    cloned = {
        "bottleneck_map": decoder_inputs["bottleneck_map"].clone(),
        "condition": decoder_inputs["condition"].clone(),
        "decoder_text": (
            None
            if decoder_inputs["decoder_text"] is None
            else decoder_inputs["decoder_text"].clone()
        ),
        "skip_maps": {
            resolution: value.clone()
            for resolution, value in decoder_inputs["skip_maps"].items()
        },
        "stage_router_weights": {
            resolution: value.clone()
            for resolution, value in decoder_inputs["stage_router_weights"].items()
        },
    }
    return cloned


def copy_decoder_inputs_(target, source):
    target["bottleneck_map"].copy_(source["bottleneck_map"])
    target["condition"].copy_(source["condition"])
    if target["decoder_text"] is not None:
        target["decoder_text"].copy_(source["decoder_text"])
    for resolution, value in source["skip_maps"].items():
        target["skip_maps"][resolution].copy_(value)
    for resolution, value in source["stage_router_weights"].items():
        target["stage_router_weights"][resolution].copy_(value)


def copy_padded_rows_(target, source, indices):
    count = int(indices.numel())
    if count == 0:
        return count
    torch.index_select(source, 0, indices, out=target[:count])
    return count


def copy_decoder_inputs_route_padded_(target, source, indices):
    copy_padded_rows_(target["bottleneck_map"], source["bottleneck_map"], indices)
    copy_padded_rows_(target["condition"], source["condition"], indices)
    if target["decoder_text"] is not None:
        copy_padded_rows_(target["decoder_text"], source["decoder_text"], indices)
    for resolution, value in source["skip_maps"].items():
        copy_padded_rows_(target["skip_maps"][resolution], value, indices)
    for resolution, value in source["stage_router_weights"].items():
        copy_padded_rows_(target["stage_router_weights"][resolution], value, indices)


@torch.inference_mode()
def select_dynamic_bottleneck_routes(model, decoder_inputs):
    batch_size = decoder_inputs["bottleneck_map"].shape[0]
    device = decoder_inputs["bottleneck_map"].device
    if hasattr(model, "_select_dynamic_bottleneck_resolutions"):
        bottleneck_resolutions, _selected_masks, _selected_counts = (
            model._select_dynamic_bottleneck_resolutions(
                decoder_inputs["stage_router_weights"],
                batch_size=batch_size,
                device=device,
            )
        )
        return bottleneck_resolutions
    if hasattr(model, "_select_dynamic_bottlenecks"):
        bottleneck_resolutions, _selected_masks = model._select_dynamic_bottlenecks(
            decoder_inputs["stage_router_weights"],
            batch_size=batch_size,
            device=device,
        )
        return bottleneck_resolutions
    raise AttributeError("model does not expose a dynamic bottleneck route selector")


class DynamicDecoderRouteCudaGraphs:
    def __init__(self, model, example_inputs, amp):
        self.model = model
        self.amp = amp
        self.static_inputs = clone_decoder_inputs(example_inputs)
        self.graphs = {}
        self.outputs = {}
        self.routes = [int(v) for v in model.dynamic_bottleneck_candidates_ascending]

    def capture(self):
        device = self.static_inputs["bottleneck_map"].device
        for route in self.routes:
            for _ in range(3):
                with autocast_context(device, self.amp):
                    self.outputs[route] = run_static_dynamic_decoder_route(
                        self.model,
                        route,
                        self.static_inputs,
                    )
            if device.type == "cuda":
                torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                with autocast_context(device, self.amp):
                    self.outputs[route] = run_static_dynamic_decoder_route(
                        self.model,
                        route,
                        self.static_inputs,
                    )
            self.graphs[route] = graph
        if device.type == "cuda":
            torch.cuda.synchronize()

    def replay(self, route, decoder_inputs):
        copy_decoder_inputs_(self.static_inputs, decoder_inputs)
        self.graphs[int(route)].replay()
        return self.outputs[int(route)]


class DynamicDecoderRoutePaddedCudaGraphs:
    def __init__(self, model, example_inputs, amp):
        self.model = model
        self.amp = amp
        self.static_inputs = {
            int(route): clone_decoder_inputs(example_inputs)
            for route in model.dynamic_bottleneck_candidates_ascending
        }
        self.graphs = {}
        self.outputs = {}
        self.routes = [int(v) for v in model.dynamic_bottleneck_candidates_ascending]
        self.final_output = None
        self.route_replays = {route: 0 for route in self.routes}
        self.route_sample_counts = {route: 0 for route in self.routes}

    def capture(self):
        device = next(iter(self.static_inputs.values()))["bottleneck_map"].device
        for route in self.routes:
            route_inputs = self.static_inputs[route]
            for _ in range(3):
                with autocast_context(device, self.amp):
                    self.outputs[route] = run_static_dynamic_decoder_route(
                        self.model,
                        route,
                        route_inputs,
                    )
            if self.final_output is None:
                self.final_output = torch.empty_like(self.outputs[route])
            if device.type == "cuda":
                torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                with autocast_context(device, self.amp):
                    self.outputs[route] = run_static_dynamic_decoder_route(
                        self.model,
                        route,
                        route_inputs,
                    )
            self.graphs[route] = graph
        if device.type == "cuda":
            torch.cuda.synchronize()

    def replay(self, bottleneck_resolutions, decoder_inputs):
        if self.final_output is None:
            raise RuntimeError("CUDA graphs must be captured before replay")
        total_count = 0
        for route in self.routes:
            group_indices = (bottleneck_resolutions == route).nonzero(
                as_tuple=False
            ).flatten()
            group_count = int(group_indices.numel())
            if group_count == 0:
                continue
            copy_decoder_inputs_route_padded_(
                self.static_inputs[route],
                decoder_inputs,
                group_indices,
            )
            self.graphs[route].replay()
            self.final_output.index_copy_(
                0,
                group_indices,
                self.outputs[route][:group_count],
            )
            self.route_replays[route] += 1
            self.route_sample_counts[route] += group_count
            total_count += group_count
        if total_count != int(bottleneck_resolutions.numel()):
            raise RuntimeError(
                "padded CUDA graph route replay did not cover the whole batch: "
                f"{total_count}/{int(bottleneck_resolutions.numel())}"
            )
        return self.final_output


@torch.inference_mode()
def benchmark_forward_cuda_graph_decoder_routes(
    model,
    batch_size,
    in_channels,
    input_size,
    device,
    warmup,
    iters,
    amp,
):
    if device.type != "cuda":
        raise ValueError("--cuda-graph-decoder-routes requires a CUDA device")
    if not getattr(model, "use_dynamic_bottleneck", False):
        raise ValueError("--cuda-graph-decoder-routes requires use_dynamic_bottleneck=true")

    x, t, y = make_dummy_inputs(batch_size, in_channels, input_size, device)
    with autocast_context(device, amp):
        example_inputs = prepare_dynamic_decoder_inputs(model, x, t, y)
    if batch_size == 1:
        route_graphs = DynamicDecoderRouteCudaGraphs(model, example_inputs, amp)
        graph_route_mode = "batch1_exact"
    else:
        route_graphs = DynamicDecoderRoutePaddedCudaGraphs(model, example_inputs, amp)
        graph_route_mode = "batch_padded"
    route_graphs.capture()

    route_counts = {route: 0 for route in route_graphs.routes}
    for _ in range(warmup):
        with autocast_context(device, amp):
            decoder_inputs = prepare_dynamic_decoder_inputs(model, x, t, y)
        if batch_size == 1:
            route = select_dynamic_bottleneck_route_batch1(model, decoder_inputs)
            _ = route_graphs.replay(route, decoder_inputs)
            route_counts[route] = route_counts.get(route, 0) + 1
        else:
            routes = select_dynamic_bottleneck_routes(model, decoder_inputs)
            _ = route_graphs.replay(routes, decoder_inputs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    memory_start = cuda_memory_snapshot(device)

    latencies_ms = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with autocast_context(device, amp):
            decoder_inputs = prepare_dynamic_decoder_inputs(model, x, t, y)
        if batch_size == 1:
            route = select_dynamic_bottleneck_route_batch1(model, decoder_inputs)
            _ = route_graphs.replay(route, decoder_inputs)
            route_counts[route] = route_counts.get(route, 0) + 1
        else:
            routes = select_dynamic_bottleneck_routes(model, decoder_inputs)
            _ = route_graphs.replay(routes, decoder_inputs)
        end.record()
        torch.cuda.synchronize()
        latencies_ms.append(start.elapsed_time(end))

    torch.cuda.synchronize()
    memory_end = cuda_memory_snapshot(device)
    if memory_start and memory_end:
        memory_end["cuda_forward_extra_peak_allocated_mb"] = (
            memory_end["cuda_max_allocated_mb"] - memory_start["cuda_allocated_mb"]
        )
        memory_end["cuda_forward_extra_peak_reserved_mb"] = (
            memory_end["cuda_max_reserved_mb"] - memory_start["cuda_reserved_mb"]
        )
    graph_stats = {
        "cuda_graph_decoder_routes": True,
        "cuda_graph_decoder_route_mode": graph_route_mode,
        "cuda_graph_captured_routes": list(route_graphs.routes),
        "cuda_graph_route_counts": dict(
            getattr(route_graphs, "route_sample_counts", route_counts)
        ),
        "cuda_graph_route_replays": dict(
            getattr(route_graphs, "route_replays", route_counts)
        ),
    }
    return latencies_ms, memory_start, memory_end, graph_stats


@torch.inference_mode()
def benchmark_sampling(
    model,
    train_args,
    batch_size,
    in_channels,
    input_size,
    device,
    sample_mode,
    num_steps,
    warmup,
    iters,
    amp,
    model_fn=None,
):
    z, _, y = make_dummy_inputs(batch_size, in_channels, input_size, device)
    if model_fn is None:
        model_fn = getattr(model, "forward_transport", model.forward)
    sample_fn = make_sample_fn(train_args, sample_mode, num_steps)

    for _ in range(warmup):
        with autocast_context(device, amp):
            _ = sample_fn(z, model_fn, y=y)[-1]
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    memory_start = cuda_memory_snapshot(device)

    latencies_ms = []
    for _ in range(iters):
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with autocast_context(device, amp):
                _ = sample_fn(z, model_fn, y=y)[-1]
            end.record()
            torch.cuda.synchronize()
            latencies_ms.append(start.elapsed_time(end))
        else:
            start_time = time.perf_counter()
            _ = sample_fn(z, model_fn, y=y)[-1]
            latencies_ms.append((time.perf_counter() - start_time) * 1000.0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    memory_end = cuda_memory_snapshot(device)
    if memory_start and memory_end:
        memory_end["cuda_sampling_extra_peak_allocated_mb"] = (
            memory_end["cuda_max_allocated_mb"] - memory_start["cuda_allocated_mb"]
        )
        memory_end["cuda_sampling_extra_peak_reserved_mb"] = (
            memory_end["cuda_max_reserved_mb"] - memory_start["cuda_reserved_mb"]
        )
    return latencies_ms, memory_start, memory_end


def summarize(latencies_ms, batch_size):
    mean_ms = statistics.fmean(latencies_ms)
    return {
        "iters": len(latencies_ms),
        "mean_ms": mean_ms,
        "median_ms": statistics.median(latencies_ms),
        "p90_ms": percentile(latencies_ms, 90),
        "p95_ms": percentile(latencies_ms, 95),
        "min_ms": min(latencies_ms),
        "max_ms": max(latencies_ms),
        "per_sample_mean_ms": mean_ms / float(batch_size),
        "throughput_samples_per_sec": 1000.0 * float(batch_size) / mean_ms,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark model inference latency.")
    parser.add_argument("--ckpt", required=True, help="Path to a .pt checkpoint")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--mode", choices=["forward", "sampling"], default="forward")
    parser.add_argument("--sample-mode", choices=["ODE", "SDE"], default="ODE")
    parser.add_argument("--num-steps", type=int, default=250)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--amp", choices=["none", "fp16", "bf16"], default="bf16")
    parser.add_argument("--weights", choices=["ema"], default="ema")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--measure-flops", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no-runtime-stats",
        action="store_true",
        help="Disable forward-pass diagnostic stats while timing latency.",
    )
    parser.add_argument(
        "--use-upfront-encoder-routing-plan",
        type=parse_optional_bool,
        default=None,
        help="Override model.params.use_upfront_encoder_routing_plan before loading.",
    )
    parser.add_argument(
        "--upfront-encoder-routing-cmr-to-edr-scale",
        type=float,
        default=None,
        help="Override model.params.upfront_encoder_routing_cmr_to_edr_scale before loading.",
    )
    parser.add_argument(
        "--use-dynamic-bottleneck-batch1-fast-path",
        type=parse_optional_bool,
        default=None,
        help="Override model.params.use_dynamic_bottleneck_batch1_fast_path before loading.",
    )
    parser.add_argument(
        "--cuda-graph-decoder-routes",
        action="store_true",
        help=(
            "Benchmark dynamic-bottleneck inference by replaying route-specific "
            "CUDA graphs for the decoder/final head. Batch sizes greater than 1 "
            "use padded static route buffers."
        ),
    )
    parser.add_argument(
        "--fused-groupnorm-gelu",
        action="store_true",
        help=(
            "Enable the inference-only Triton GroupNorm(1)+GELU kernels in "
            "hierarchy convolution blocks."
        ),
    )
    parser.add_argument(
        "--compression-router-batch1-fast-path",
        action="store_true",
        help=(
            "Use direct single-expert CMR execution for inference batch size 1."
        ),
    )
    parser.add_argument(
        "--encoder-depth-batch1-fast-path",
        action="store_true",
        help="Execute only the selected EDR depth directly for inference batch size 1.",
    )
    parser.add_argument(
        "--cuda-graph-encoder-depth-routes",
        action="store_true",
        help="Capture shallow/base/deep EDR execution graphs for batch-1 inference.",
    )
    parser.add_argument(
        "--bf16-batch1-graphs",
        action="store_true",
        help="Use native BF16 autocast arithmetic with segmented encoder/decoder CUDA graphs.",
    )
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
    torch.backends.cudnn.benchmark = True

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.bf16_batch1_graphs:
        if device.type != "cuda" or args.batch_size != 1 or args.amp != "bf16":
            raise ValueError("--bf16-batch1-graphs requires CUDA, --batch-size 1 and --amp bf16")
        if args.cuda_graph_decoder_routes or args.cuda_graph_encoder_depth_routes:
            raise ValueError("--bf16-batch1-graphs already captures all encoder/decoder routes")
        args.no_runtime_stats = True
    checkpoint_path = Path(args.ckpt).expanduser().resolve()
    model, train_args, in_channels, input_size = load_model_from_checkpoint(
        checkpoint_path,
        device,
        args.weights,
        model_overrides={
            "use_upfront_encoder_routing_plan": args.use_upfront_encoder_routing_plan,
            "upfront_encoder_routing_cmr_to_edr_scale": (
                args.upfront_encoder_routing_cmr_to_edr_scale
            ),
            "use_dynamic_bottleneck_batch1_fast_path": (
                args.use_dynamic_bottleneck_batch1_fast_path
            ),
        },
    )
    set_runtime_stats(model, not args.no_runtime_stats)
    if args.fused_groupnorm_gelu:
        set_module_attr(model, "use_fused_groupnorm_gelu", True)
    if args.compression_router_batch1_fast_path:
        set_module_attr(model, "use_compression_router_batch1_fast_path", True)
    if args.encoder_depth_batch1_fast_path:
        set_module_attr(model, "use_encoder_depth_batch1_fast_path", True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    model_memory = cuda_memory_snapshot(device)
    params = parameter_summary(model)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    encoder_graphs = []
    if args.cuda_graph_encoder_depth_routes:
        if device.type != "cuda" or args.mode != "forward" or args.batch_size != 1:
            raise ValueError(
                "--cuda-graph-encoder-depth-routes requires CUDA forward mode "
                "with --batch-size 1"
            )
        if not args.encoder_depth_batch1_fast_path:
            raise ValueError(
                "--cuda-graph-encoder-depth-routes requires "
                "--encoder-depth-batch1-fast-path"
            )
        with torch.random.fork_rng(devices=[device]):
            example_x, example_t, example_y = make_dummy_inputs(
                1, in_channels, input_size, device
            )
            encoder_graphs = install_encoder_depth_batch1_cuda_graphs(
                model,
                example_x,
                example_t,
                example_y,
                amp=args.amp,
            )

    graph_result = {}
    bf16_runner = None
    if args.bf16_batch1_graphs:
        with torch.random.fork_rng(devices=[device]):
            example_x, example_t, _ = make_dummy_inputs(1, in_channels, input_size, device)
            bf16_runner = BF16Batch1Inference(model, example_x, example_t)
        graph_result = {
            "cuda_graph_encoder_segments": len(bf16_runner.encoder_graphs),
            "cuda_graph_encoder_branches": sum(len(bank) for bank in bf16_runner.encoder_graphs),
            "cuda_graph_captured_routes": list(bf16_runner.routes),
        }
    if args.mode == "forward":
        if args.cuda_graph_decoder_routes:
            (
                latencies_ms,
                memory_start,
                memory_end,
                graph_result,
            ) = benchmark_forward_cuda_graph_decoder_routes(
                model,
                args.batch_size,
                in_channels,
                input_size,
                device,
                args.warmup,
                args.iters,
                args.amp,
            )
        else:
            latencies_ms, memory_start, memory_end = benchmark_forward(
                model,
                args.batch_size,
                in_channels,
                input_size,
                device,
                args.warmup,
                args.iters,
                args.amp,
                model_fn=bf16_runner,
            )
    else:
        if args.cuda_graph_decoder_routes:
            raise ValueError("--cuda-graph-decoder-routes supports --mode forward only")
        latencies_ms, memory_start, memory_end = benchmark_sampling(
            model,
            train_args,
            args.batch_size,
            in_channels,
            input_size,
            device,
            args.sample_mode,
            args.num_steps,
            args.warmup,
            args.iters,
            args.amp,
            model_fn=bf16_runner,
        )
    flops_result = {}
    if args.measure_flops:
        if args.mode != "forward":
            raise ValueError("--measure-flops is currently supported for --mode forward only")
        flops_result = measure_forward_flops(
            model,
            args.batch_size,
            in_channels,
            input_size,
            device,
        )

    result = {
        "checkpoint": str(checkpoint_path),
        "model": OmegaConf.select(train_args, "model.name", default="unknown"),
        "mode": args.mode,
        "sample_mode": args.sample_mode if args.mode == "sampling" else None,
        "num_steps": args.num_steps if args.mode == "sampling" else None,
        "batch_size": args.batch_size,
        "input_shape": [args.batch_size, in_channels, input_size, input_size],
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "amp": args.amp,
        "allow_tf32": bool(args.allow_tf32),
        "cudnn_benchmark": True,
        "torch": torch.__version__,
        "warmup": args.warmup,
        "seed": args.seed,
        "bf16_batch1_graphs": bool(args.bf16_batch1_graphs),
        "weights": args.weights,
        "runtime_stats_enabled": not args.no_runtime_stats,
        "fused_groupnorm_gelu": bool(args.fused_groupnorm_gelu),
        "compression_router_batch1_fast_path": bool(
            args.compression_router_batch1_fast_path
        ),
        "encoder_depth_batch1_fast_path": bool(
            args.encoder_depth_batch1_fast_path
        ),
        "cuda_graph_encoder_depth_routes": bool(
            args.cuda_graph_encoder_depth_routes
        ),
        "cuda_graph_encoder_depth_stages": encoder_graphs,
        **graph_result,
        **params,
        "model_memory_after_load": model_memory,
        "memory_before_timed_loop": memory_start,
        "memory_after_timed_loop": memory_end,
        **flops_result,
        **summarize(latencies_ms, args.batch_size),
    }

    print(json.dumps(result, indent=2, sort_keys=True))
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
