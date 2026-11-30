"""Triton GroupNorm(1) + GELU kernels used by fixed-shape MoH inference.

The hierarchy backbone repeatedly runs ``GroupNorm(1) -> GELU`` on relatively
small feature maps.  PyTorch launches a statistics kernel, an affine kernel and
a separate GELU kernel for every occurrence.  The kernels below retain the
FP32 reduction used by GroupNorm but fuse affine normalization and exact GELU
into the output pass.  The NHWC entry point additionally performs the layout
conversion required by cuDNN convolutions.

This is deliberately an opt-in inference path.  Training continues to use the
stock PyTorch implementation, so checkpoint/state-dict compatibility is not
affected.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised only in CPU-only installs.
    triton = None
    tl = None


_REDUCE_BLOCK = 2048
_APPLY_BLOCK = 1024
# Three launches are needed for the numerically stable full-map reduction.
# Below this size the stock PyTorch kernels are faster on an RTX A6000.
_MIN_FUSED_ELEMENTS_PER_SAMPLE = 256 * 32 * 32


if triton is not None:

    @triton.jit
    def _partial_moments_kernel(
        x_ptr,
        partial_sum_ptr,
        partial_sq_ptr,
        n_elements: tl.constexpr,
        chunks_per_batch: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        program = tl.program_id(0)
        batch_idx = program // chunks_per_batch
        chunk_idx = program - batch_idx * chunks_per_batch
        offsets = chunk_idx * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        values = tl.load(
            x_ptr + batch_idx * n_elements + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(partial_sum_ptr + program, tl.sum(values, axis=0))
        tl.store(partial_sq_ptr + program, tl.sum(values * values, axis=0))


    @triton.jit
    def _finalize_moments_kernel(
        partial_sum_ptr,
        partial_sq_ptr,
        mean_ptr,
        rstd_ptr,
        n_elements: tl.constexpr,
        chunks_per_batch: tl.constexpr,
        eps: tl.constexpr,
        STATS_BLOCK: tl.constexpr,
    ):
        batch_idx = tl.program_id(0)
        offsets = tl.arange(0, STATS_BLOCK)
        mask = offsets < chunks_per_batch
        base = batch_idx * chunks_per_batch
        total = tl.sum(
            tl.load(partial_sum_ptr + base + offsets, mask=mask, other=0.0),
            axis=0,
        )
        total_sq = tl.sum(
            tl.load(partial_sq_ptr + base + offsets, mask=mask, other=0.0),
            axis=0,
        )
        mean = total / n_elements
        variance = tl.maximum(total_sq / n_elements - mean * mean, 0.0)
        tl.store(mean_ptr + batch_idx, mean)
        tl.store(rstd_ptr + batch_idx, tl.rsqrt(variance + eps))


    @triton.jit
    def _groupnorm_gelu_nchw_kernel(
        x_ptr,
        weight_ptr,
        bias_ptr,
        mean_ptr,
        rstd_ptr,
        output_ptr,
        n_elements: tl.constexpr,
        spatial_size: tl.constexpr,
        chunks_per_batch: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        program = tl.program_id(0)
        batch_idx = program // chunks_per_batch
        chunk_idx = program - batch_idx * chunks_per_batch
        offsets = chunk_idx * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        channels = offsets // spatial_size
        values = tl.load(
            x_ptr + batch_idx * n_elements + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        weight = tl.load(weight_ptr + channels, mask=mask, other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + channels, mask=mask, other=0.0).to(tl.float32)
        normalized = (
            (values - tl.load(mean_ptr + batch_idx))
            * tl.load(rstd_ptr + batch_idx)
            * weight
            + bias
        )
        activated = 0.5 * normalized * (
            1.0 + tl.erf(normalized * 0.7071067811865476)
        )
        tl.store(
            output_ptr + batch_idx * n_elements + offsets,
            activated,
            mask=mask,
        )


    @triton.jit
    def _groupnorm_gelu_nhwc_to_nchw_kernel(
        x_ptr,
        weight_ptr,
        bias_ptr,
        mean_ptr,
        rstd_ptr,
        raw_nchw_ptr,
        output_ptr,
        n_elements: tl.constexpr,
        channels: tl.constexpr,
        spatial_size: tl.constexpr,
        chunks_per_batch: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        program = tl.program_id(0)
        batch_idx = program // chunks_per_batch
        chunk_idx = program - batch_idx * chunks_per_batch
        nchw_offsets = chunk_idx * BLOCK + tl.arange(0, BLOCK)
        mask = nchw_offsets < n_elements
        channel_idx = nchw_offsets // spatial_size
        spatial_idx = nchw_offsets - channel_idx * spatial_size
        nhwc_offsets = spatial_idx * channels + channel_idx
        values = tl.load(
            x_ptr + batch_idx * n_elements + nhwc_offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        weight = tl.load(weight_ptr + channel_idx, mask=mask, other=0.0).to(
            tl.float32
        )
        bias = tl.load(bias_ptr + channel_idx, mask=mask, other=0.0).to(tl.float32)
        normalized = (
            (values - tl.load(mean_ptr + batch_idx))
            * tl.load(rstd_ptr + batch_idx)
            * weight
            + bias
        )
        activated = 0.5 * normalized * (
            1.0 + tl.erf(normalized * 0.7071067811865476)
        )
        output_offsets = batch_idx * n_elements + nchw_offsets
        tl.store(raw_nchw_ptr + output_offsets, values, mask=mask)
        tl.store(output_ptr + output_offsets, activated, mask=mask)


def supports_fused_group_norm_gelu(x: torch.Tensor, norm) -> bool:
    return bool(
        triton is not None
        and x.is_cuda
        and x.is_contiguous()
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and getattr(norm, "num_groups", None) == 1
        and getattr(norm, "affine", False)
        and getattr(norm, "weight", None) is not None
        and getattr(norm, "bias", None) is not None
        and not torch.is_grad_enabled()
        # The legacy reduction/affine kernel is not numerically equivalent to
        # PyTorch's FP32 GroupNorm under BF16 autocast. Use native arithmetic;
        # route-specific CUDA graphs still remove Python/launch overhead.
        and not (
            torch.is_autocast_enabled()
            and torch.get_autocast_gpu_dtype() == torch.bfloat16
        )
        and x.numel() // max(1, int(x.shape[0])) >= _MIN_FUSED_ELEMENTS_PER_SAMPLE
    )


def _workspace(norm, x: torch.Tensor, batch_size: int, chunks_per_batch: int):
    key = (x.device, int(batch_size), int(chunks_per_batch))
    workspace = getattr(norm, "_moh_fused_gn_workspace", None)
    if workspace is None or workspace[0] != key:
        partial_sum = torch.empty(
            (batch_size, chunks_per_batch), device=x.device, dtype=torch.float32
        )
        partial_sq = torch.empty_like(partial_sum)
        mean = torch.empty((batch_size,), device=x.device, dtype=torch.float32)
        rstd = torch.empty_like(mean)
        workspace = (key, partial_sum, partial_sq, mean, rstd)
        # Plain attributes intentionally keep these scratch tensors out of the
        # state dict. Each GroupNorm owns its workspace, which is graph-safe and
        # avoids cross-stream aliasing between different layers.
        norm._moh_fused_gn_workspace = workspace
    return workspace[1:]


def _moments(x: torch.Tensor, norm, n_elements: int):
    batch_size = int(x.shape[0])
    chunks_per_batch = triton.cdiv(n_elements, _REDUCE_BLOCK)
    partial_sum, partial_sq, mean, rstd = _workspace(
        norm, x, batch_size, chunks_per_batch
    )
    _partial_moments_kernel[(batch_size * chunks_per_batch,)](
        x,
        partial_sum,
        partial_sq,
        n_elements=n_elements,
        chunks_per_batch=chunks_per_batch,
        BLOCK=_REDUCE_BLOCK,
        num_warps=8,
    )
    _finalize_moments_kernel[(batch_size,)](
        partial_sum,
        partial_sq,
        mean,
        rstd,
        n_elements=n_elements,
        chunks_per_batch=chunks_per_batch,
        eps=float(norm.eps),
        STATS_BLOCK=triton.next_power_of_2(chunks_per_batch),
        num_warps=4,
    )
    return mean, rstd


def fused_group_norm_gelu(
    x: torch.Tensor,
    norm,
    *,
    enabled: bool = True,
) -> torch.Tensor:
    """Apply GroupNorm(1) and exact GELU to a contiguous NCHW tensor."""
    if not enabled or not supports_fused_group_norm_gelu(x, norm):
        return F.gelu(norm(x))
    if x.ndim != 4:
        return F.gelu(norm(x))
    batch_size, channels, height, width = map(int, x.shape)
    spatial_size = height * width
    n_elements = channels * spatial_size
    mean, rstd = _moments(x, norm, n_elements)
    output = torch.empty_like(x)
    chunks_per_batch = triton.cdiv(n_elements, _APPLY_BLOCK)
    _groupnorm_gelu_nchw_kernel[(batch_size * chunks_per_batch,)](
        x,
        norm.weight,
        norm.bias,
        mean,
        rstd,
        output,
        n_elements=n_elements,
        spatial_size=spatial_size,
        chunks_per_batch=chunks_per_batch,
        BLOCK=_APPLY_BLOCK,
        num_warps=8,
    )
    return output


def fused_nhwc_group_norm_gelu_to_nchw(
    x: torch.Tensor,
    norm,
    *,
    enabled: bool = True,
):
    """Transpose NHWC to NCHW while applying GroupNorm(1) + exact GELU.

    Returns both the raw NCHW input (for the residual path) and the activated
    NCHW tensor (for the convolution path).
    """
    if (
        not enabled
        or not supports_fused_group_norm_gelu(x, norm)
        or x.ndim != 4
    ):
        raw = x.permute(0, 3, 1, 2).contiguous()
        return raw, F.gelu(norm(raw))
    batch_size, height, width, channels = map(int, x.shape)
    spatial_size = height * width
    n_elements = channels * spatial_size
    mean, rstd = _moments(x, norm, n_elements)
    raw = torch.empty(
        (batch_size, channels, height, width), device=x.device, dtype=x.dtype
    )
    output = torch.empty_like(raw)
    chunks_per_batch = triton.cdiv(n_elements, _APPLY_BLOCK)
    _groupnorm_gelu_nhwc_to_nchw_kernel[(batch_size * chunks_per_batch,)](
        x,
        norm.weight,
        norm.bias,
        mean,
        rstd,
        raw,
        output,
        n_elements=n_elements,
        channels=channels,
        spatial_size=spatial_size,
        chunks_per_batch=chunks_per_batch,
        BLOCK=_APPLY_BLOCK,
        num_warps=8,
    )
    return raw, output
