"""MoH release core; unused top-level experimental definitions removed.

Retained definitions preserve their research-source implementation.
See docs/RELEASE_SCOPE.md for compatibility and provenance.
"""

import math

import torch

import torch.nn as nn

import torch.nn.functional as F

from timm.models.vision_transformer import PatchEmbed

from model_zigma import (
    RMSNorm,
    PatchEmbed_Video,
    TimestepEmbedder,
    LabelEmbedder,
    HierarchicalFinalLayer,
    compute_window_grid_size,
    pool_tokens,
    map_to_tokens,
    tokens_to_map,
    create_block,
    build_scan_block_kwargs,
    get_2d_sincos_pos_embed,
    layer_norm_fn,
    rms_norm_fn,
)

def parse_stage_resolution_spec(stage_spec):
    if stage_spec is None:
        return []
    if isinstance(stage_spec, str):
        parts = [part.strip() for part in stage_spec.split(",") if part.strip()]
    elif isinstance(stage_spec, (list, tuple)):
        parts = list(stage_spec)
    else:
        raise ValueError(f"Unsupported fusion_selected_stages type: {type(stage_spec)}")

    normalized = []
    for part in parts:
        if isinstance(part, str):
            token = part.lower().replace("x", "").strip()
            normalized.append(int(token))
        else:
            normalized.append(int(part))
    return normalized

class AnchorPositionalEmbedding(nn.Module):
    def __init__(self, anchor_resolution, dim, device, dtype):
        super().__init__()
        self.anchor_resolution = anchor_resolution
        self.pos_embed = nn.Parameter(
            torch.zeros(1, anchor_resolution, anchor_resolution, dim, device=device, dtype=dtype)
        )
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, stage_map):
        return stage_map + self.pos_embed

class StageTimestepGate(nn.Module):
    def __init__(self, cond_dim, device, dtype):
        super().__init__()
        self.norm = nn.LayerNorm(cond_dim, eps=1e-6, device=device, dtype=dtype)
        self.linear = nn.Linear(cond_dim, 1, device=device, dtype=dtype)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def compute_gate(self, condition, batch_size):
        return torch.sigmoid(self.linear(self.norm(condition))).view(
            batch_size, 1, 1, 1
        )

    def forward(self, stage_map, condition):
        gate = self.compute_gate(condition, stage_map.shape[0])
        return stage_map * gate, gate

class ConvUpsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels, *, upsample, device, dtype):
        super().__init__()
        self.upsample = upsample
        self.norm1 = nn.GroupNorm(1, in_channels, eps=1e-6).to(device).to(dtype)
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            device=device,
            dtype=dtype,
        )
        self.norm2 = nn.GroupNorm(1, out_channels, eps=1e-6).to(device).to(dtype)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            device=device,
            dtype=dtype,
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                device=device,
                dtype=dtype,
            )
        )

    def forward(self, x):
        residual = x
        if self.upsample:
            x = F.interpolate(x, scale_factor=2.0, mode="nearest")
            residual = F.interpolate(residual, scale_factor=2.0, mode="nearest")

        x = self.conv1(F.gelu(self.norm1(x)))
        x = self.conv2(F.gelu(self.norm2(x)))
        residual = self.skip(residual)
        return x + residual

