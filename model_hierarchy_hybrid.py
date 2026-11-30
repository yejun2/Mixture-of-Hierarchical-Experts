"""MoH release core; unused top-level experimental definitions removed.

Retained definitions preserve their research-source implementation.
See docs/RELEASE_SCOPE.md for compatibility and provenance.
"""

import math

import re

import copy

import torch

import torch.nn as nn

import torch.nn.functional as F

from timm.models.vision_transformer import PatchEmbed

from model_hierarchy_only import (
    AnchorPositionalEmbedding,
    ConvUpsampleBlock,
    StageTimestepGate,
    parse_stage_resolution_spec,
)

from model_zigma import (
    RMSNorm,
    LabelEmbedder,
    PatchEmbed_Video,
    TimestepEmbedder,
    build_scan_block_kwargs,
    compute_window_grid_size,
    create_block,
    get_2d_sincos_pos_embed,
    layer_norm_fn,
    map_to_tokens,
    rms_norm_fn,
    tokens_to_map,
)

from moh_cuda import (
    fused_group_norm_gelu,
    fused_nhwc_group_norm_gelu_to_nchw,
)

def parse_stage_override_spec(stage_spec, value_parser=int):
    if stage_spec is None:
        return {}
    if isinstance(stage_spec, dict):
        items = list(stage_spec.items())
    elif isinstance(stage_spec, str):
        normalized = stage_spec.strip()
        if not normalized:
            return {}
        items = []
        for part in normalized.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" not in part:
                raise ValueError(
                    "Expected stage override entries like '32:2,16:1', "
                    f"got {stage_spec!r}"
                )
            items.append(tuple(piece.strip() for piece in part.split(":", 1)))
    elif isinstance(stage_spec, (list, tuple)):
        items = []
        for part in stage_spec:
            if isinstance(part, str):
                if ":" not in part:
                    raise ValueError(
                        "Expected stage override entries like '32:2,16:1', "
                        f"got {stage_spec!r}"
                    )
                items.append(tuple(piece.strip() for piece in part.split(":", 1)))
            elif isinstance(part, (list, tuple)) and len(part) == 2:
                items.append((part[0], part[1]))
            else:
                raise ValueError(f"Unsupported stage override entry: {part!r}")
    else:
        raise ValueError(f"Unsupported stage override spec type: {type(stage_spec)}")

    parsed = {}
    for resolution, value in items:
        if isinstance(resolution, str):
            resolution = int(resolution.lower().replace("x", "").strip())
        else:
            resolution = int(resolution)
        parsed[resolution] = value_parser(value)
    return parsed

def parse_stage_string_override_spec(stage_spec):
    """Parse resolution:value entries while allowing comma-separated value payloads."""
    if stage_spec is None:
        return {}
    if isinstance(stage_spec, str):
        text = stage_spec.strip()
        if not text or text.lower() in {"none", "null"}:
            return {}
        entries = re.split(r";|\|", text)
    else:
        entries = stage_spec

    parsed = {}
    for entry in entries:
        if entry is None:
            continue
        entry = str(entry).strip()
        if not entry:
            continue
        if ":" not in entry:
            raise ValueError(
                "Stage string overrides must use resolution:value entries, "
                f"got {entry!r}"
            )
        key, value = entry.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            raise ValueError(f"Invalid stage override entry: {entry!r}")
        parsed[int(key)] = value
    return parsed

def parse_csv_spec(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]

def parse_bool_value(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Unsupported boolean value: {value!r}")

def parse_compute_preset_spec(preset_spec):
    if preset_spec is None:
        return [
            ("small", 1, 0.75),
            ("base", 2, 1.0),
            ("large", 4, 1.25),
        ]
    if isinstance(preset_spec, str):
        normalized = preset_spec.strip()
        if not normalized:
            return []
        parts = [part.strip() for part in normalized.split(",") if part.strip()]
    elif isinstance(preset_spec, (list, tuple)):
        parts = list(preset_spec)
    else:
        raise ValueError(f"Unsupported compute preset spec type: {type(preset_spec)}")

    presets = []
    for part in parts:
        if isinstance(part, str):
            pieces = [piece.strip() for piece in part.split(":")]
            if len(pieces) != 3:
                raise ValueError(
                    "Expected compute preset entries like 'small:1:0.75', "
                    f"got {part!r}"
                )
            name, depth, dim_multiplier = pieces
        elif isinstance(part, (list, tuple)) and len(part) == 3:
            name, depth, dim_multiplier = part
        else:
            raise ValueError(f"Unsupported compute preset entry: {part!r}")
        depth = int(depth)
        dim_multiplier = float(dim_multiplier)
        if depth <= 0:
            raise ValueError(f"Compute preset depth must be positive, got {part!r}")
        if dim_multiplier <= 0:
            raise ValueError(
                f"Compute preset dim multiplier must be positive, got {part!r}"
            )
        presets.append((str(name), depth, dim_multiplier))
    return presets

def parse_stage_compute_preset_override_spec(override_spec):
    if override_spec is None:
        return {}
    if isinstance(override_spec, str):
        normalized = override_spec.strip()
        if not normalized:
            return {}
        parts = [part.strip() for part in normalized.split(";") if part.strip()]
    elif isinstance(override_spec, dict):
        return {
            int(resolution): parse_compute_preset_spec(presets)
            for resolution, presets in override_spec.items()
        }
    else:
        raise ValueError(
            "Unsupported stage compute preset override type: "
            f"{type(override_spec)}"
        )

    parsed = {}
    for part in parts:
        if "=" not in part:
            raise ValueError(
                "Expected stage compute preset overrides like "
                "'16=small:3:0.75,base:4:1.0,large:4:1.25;32=...', "
                f"got {part!r}"
            )
        resolution, preset_spec = part.split("=", 1)
        parsed[int(resolution.strip().lower().replace("x", ""))] = (
            parse_compute_preset_spec(preset_spec)
        )
    return parsed

def round_dim_to_multiple(value, multiple=8):
    return max(multiple, int(round(float(value) / multiple)) * multiple)

def is_auto_stage_spec(stage_spec):
    return stage_spec is None or (
        isinstance(stage_spec, str)
        and stage_spec.strip().lower() in {"", "auto", "default"}
    )

def resolve_stage_spec(stage_spec, auto_resolutions):
    if is_auto_stage_spec(stage_spec):
        return [int(resolution) for resolution in auto_resolutions]
    return parse_stage_resolution_spec(stage_spec)

class FactorizedRouterMLP(nn.Module):
    def __init__(self, condition_dim, feature_dim, num_outputs, device, dtype):
        super().__init__()
        hidden_dim = max(condition_dim, feature_dim, 128)
        self.condition_norm = nn.LayerNorm(
            condition_dim, eps=1e-6, device=device, dtype=dtype
        )
        self.summary_norm = nn.LayerNorm(
            feature_dim * 2, eps=1e-6, device=device, dtype=dtype
        )
        self.resolution_embed = nn.Parameter(
            torch.zeros(1, condition_dim, device=device, dtype=dtype)
        )
        self.input_proj = nn.Linear(
            condition_dim * 2 + feature_dim * 2,
            hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.output_proj = nn.Linear(
            hidden_dim,
            num_outputs,
            device=device,
            dtype=dtype,
        )
        nn.init.normal_(self.resolution_embed, std=0.02)
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, condition, stage_map):
        summary_mean = stage_map.mean(dim=(1, 2))
        summary_std = stage_map.float().std(dim=(1, 2), unbiased=False).to(stage_map)
        summary = self.summary_norm(torch.cat([summary_mean, summary_std], dim=-1))
        condition_summary = self.condition_norm(condition)
        resolution_embed = self.resolution_embed.expand(condition.shape[0], -1)
        hidden = F.gelu(
            self.input_proj(
                torch.cat([condition_summary, summary, resolution_embed], dim=-1)
            )
        )
        return self.output_proj(hidden)

class StageContributionRouter(nn.Module):
    def __init__(
        self,
        resolutions,
        condition_dim,
        feature_dim,
        top_k,
        weight_floor,
        max_weight,
        weight_mode,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.resolutions = [int(resolution) for resolution in resolutions]
        self.top_k = int(top_k)
        self.weight_floor = float(weight_floor)
        self.max_weight = None if max_weight is None else float(max_weight)
        self.weight_mode = str(weight_mode).strip().lower()
        if self.weight_mode in {"prob", "probability", "weighted"}:
            self.weight_mode = "equal_selection"
        elif self.weight_mode in {"selection", "mask", "hard", "equal", "equal_selection"}:
            self.weight_mode = "equal_selection"
        else:
            raise ValueError(
                "stage router weight_mode must be 'equal_selection', "
                f"got {weight_mode!r}"
            )
        self.weight_floor = 0.0
        self.routers = nn.ModuleDict(
            {
                str(resolution): FactorizedRouterMLP(
                    condition_dim,
                    feature_dim,
                    1,
                    device,
                    dtype,
                )
                for resolution in self.resolutions
            }
        )

    def forward(self, condition, skip_maps):
        available = [
            resolution for resolution in self.resolutions if resolution in skip_maps
        ]
        if not available:
            return {}, {}
        raw_logits = torch.cat(
            [
                self.routers[str(resolution)](condition, skip_maps[resolution])
                for resolution in available
            ],
            dim=-1,
        )
        probabilities = torch.softmax(raw_logits, dim=-1)
        k = min(max(1, self.top_k), raw_logits.shape[-1])
        if k < raw_logits.shape[-1]:
            topk_indices = torch.topk(raw_logits, k=k, dim=-1).indices
            mask = torch.zeros_like(raw_logits, dtype=torch.bool)
            mask.scatter_(
                dim=-1,
                index=topk_indices,
                src=torch.ones_like(topk_indices, dtype=torch.bool),
            )
        else:
            mask = torch.ones_like(raw_logits, dtype=torch.bool)
        hard_weights = mask.to(dtype=probabilities.dtype) / float(k)
        # Sparse top-k routing for fusion: the router chooses which stages are
        # used, and all selected stages receive the same forward weight.
        weights = hard_weights + probabilities - probabilities.detach()
        weight_map = {
            resolution: weights[:, idx].view(-1, 1, 1, 1)
            for idx, resolution in enumerate(available)
        }
        if not bool(getattr(self, "collect_runtime_stats", True)):
            return weight_map, {"enabled": True}
        stats = {
            "enabled": True,
            "top_k": int(k),
            "weight_mode": self.weight_mode,
            "resolutions": list(available),
            "logits": {
                resolution: raw_logits[:, idx].mean().detach()
                for idx, resolution in enumerate(available)
            },
            "probabilities": {
                resolution: probabilities[:, idx].mean().detach()
                for idx, resolution in enumerate(available)
            },
            "selected_fractions": {
                resolution: mask[:, idx].float().mean().detach()
                for idx, resolution in enumerate(available)
            },
            "weights": {
                resolution: weights[:, idx].mean().detach()
                for idx, resolution in enumerate(available)
            },
            "max_weight": weights.max().detach(),
            "min_weight": weights.min().detach(),
            "entropy": (
                -(probabilities * probabilities.clamp_min(1e-8).log())
                .sum(dim=-1)
                .mean()
                .detach()
            ),
        }
        return weight_map, stats

class IntegratedHierarchicalRoutingController(nn.Module):
    def __init__(
        self,
        resolutions,
        condition_dim,
        feature_dim,
        top_k,
        hidden_dim,
        use_channel_gate,
        channel_gate_scale,
        stage_select_mode,
        stage_select_threshold,
        stage_select_threshold_margin,
        stage_select_warmup_steps,
        stage_select_warmup_min_selected,
        stage_select_warmup_threshold_margin,
        stage_min_selected,
        stage_balance_mode,
        stage_use_scale_prior_context,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.resolutions = [int(resolution) for resolution in resolutions]
        self.resolution_to_index = {
            resolution: idx for idx, resolution in enumerate(self.resolutions)
        }
        self.top_k = int(top_k)
        self.feature_dim = int(feature_dim)
        self.use_channel_gate = bool(use_channel_gate)
        self.channel_gate_scale = float(channel_gate_scale)
        self.stage_select_mode = str(stage_select_mode).strip().lower()
        if self.stage_select_mode in {"topk", "top_k", "fixed_topk", "fixed"}:
            self.stage_select_mode = "topk"
        elif self.stage_select_mode in {
            "adaptive_topk",
            "adaptive_top_k",
            "variable_topk",
            "variable_top_k",
            "learned_k",
        }:
            self.stage_select_mode = "adaptive_topk"
        elif self.stage_select_mode in {
            "adaptive",
            "threshold",
            "sigmoid",
            "independent",
        }:
            self.stage_select_mode = "adaptive"
        elif self.stage_select_mode in {
            "relu",
            "relu_gate",
            "relu_routing",
            "relu_threshold",
            "ssr_relu",
            "remoe",
            "remoe_relu",
        }:
            self.stage_select_mode = "relu"
        else:
            raise ValueError(
                "integrated_controller_stage_select_mode must be 'topk', "
                f"'adaptive', 'adaptive_topk', or 'relu', got {stage_select_mode!r}"
            )
        threshold_spec = str(stage_select_threshold).strip().lower()
        self.stage_select_threshold_mode = "fixed"
        if threshold_spec in {
            "mean",
            "avg",
            "average",
            "prob_mean",
            "prob_avg",
            "probability_mean",
            "probability_avg",
            "stage_prob_mean",
            "stage_probability_mean",
            "running_prob_mean",
            "cumulative_prob_mean",
        }:
            self.stage_select_threshold = 0.0
            self.stage_select_threshold_mode = "cumulative_prob_mean"
        else:
            self.stage_select_threshold = float(stage_select_threshold)
        self.stage_select_threshold_margin = float(stage_select_threshold_margin)
        self.stage_select_warmup_steps = int(stage_select_warmup_steps)
        self.stage_select_warmup_min_selected = int(stage_select_warmup_min_selected)
        self.stage_select_warmup_threshold_margin = float(
            stage_select_warmup_threshold_margin
        )
        self.stage_min_selected = int(stage_min_selected)
        self.stage_balance_mode = str(stage_balance_mode).strip().lower()
        self.stage_use_scale_prior_context = bool(stage_use_scale_prior_context)
        if self.stage_balance_mode in {"", "none", "off", "false", "0"}:
            self.stage_balance_mode = "none"
        elif self.stage_balance_mode in {"batch", "balanced", "balance"}:
            self.stage_balance_mode = "batch"
        elif self.stage_balance_mode in {
            "batch_center",
            "batch_centered",
        }:
            self.stage_balance_mode = "batch_center"
        elif self.stage_balance_mode in {
            "center",
            "centered",
            "logit_center",
            "logit_centered",
        }:
            self.stage_balance_mode = "logit_center"
        else:
            raise ValueError(
                "integrated_controller_stage_balance_mode must be 'none', "
                f"'batch', 'batch_center', or 'logit_center', got {stage_balance_mode!r}"
            )
        self.max_resolution = max(self.resolutions) if self.resolutions else 1
        hidden_dim = (
            max(condition_dim, feature_dim, 128)
            if hidden_dim is None
            else int(hidden_dim)
        )
        if self.top_k <= 0:
            raise ValueError(
                f"integrated controller top_k must be positive, got {top_k}"
            )
        if (
            self.stage_select_mode != "relu"
            and self.stage_select_threshold_mode == "fixed"
            and not 0.0 < self.stage_select_threshold < 1.0
        ):
            raise ValueError(
                "integrated_controller_stage_select_threshold must be in (0, 1) "
                "or one of {'prob_mean', 'cumulative_prob_mean', 'mean'}, "
                f"got {stage_select_threshold}"
            )
        if not 0.0 <= self.stage_select_threshold_margin < 1.0:
            raise ValueError(
                "integrated_controller_stage_select_threshold_margin must be in "
                f"[0, 1), got {stage_select_threshold_margin}"
            )
        if self.stage_select_warmup_steps < 0:
            raise ValueError(
                "integrated_controller_stage_select_warmup_steps must be "
                f"non-negative, got {stage_select_warmup_steps}"
            )
        if self.stage_select_warmup_min_selected < 0:
            raise ValueError(
                "integrated_controller_stage_select_warmup_min_selected must be "
                f"non-negative, got {stage_select_warmup_min_selected}"
            )
        if not 0.0 <= self.stage_select_warmup_threshold_margin < 1.0:
            raise ValueError(
                "integrated_controller_stage_select_warmup_threshold_margin must "
                f"be in [0, 1), got {stage_select_warmup_threshold_margin}"
            )
        if self.stage_min_selected <= 0:
            raise ValueError(
                "integrated_controller_stage_min_selected must be positive, "
                f"got {stage_min_selected}"
            )
        self.register_buffer(
            "stage_probability_running_mean",
            torch.zeros(
                len(self.resolutions),
                device=device,
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "stage_probability_running_count",
            torch.zeros((), device=device, dtype=torch.float32),
        )
        self.register_buffer(
            "stage_selection_warmup_updates",
            torch.zeros((), device=device, dtype=torch.float32),
        )

        self.condition_norm = nn.LayerNorm(
            condition_dim, eps=1e-6, device=device, dtype=dtype
        )
        self.summary_norm = nn.LayerNorm(
            feature_dim * 2, eps=1e-6, device=device, dtype=dtype
        )
        self.scale_prior_proj = nn.Linear(
            condition_dim,
            hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.scale_prior_head = nn.Linear(
            hidden_dim,
            len(self.resolutions),
            device=device,
            dtype=dtype,
        )
        self.stage_feature_proj = nn.Linear(
            feature_dim * 2,
            hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.stage_condition_proj = nn.Linear(
            condition_dim + len(self.resolutions) * 2,
            hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.stage_score_head = nn.Linear(
            hidden_dim,
            1,
            device=device,
            dtype=dtype,
        )
        self.compression_proj = nn.Linear(
            condition_dim + feature_dim * 2 + len(self.resolutions) * 2 + 2,
            hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.compression_stage_selection_proj = (
            nn.Linear(
                len(self.resolutions) * 2 + 1,
                hidden_dim,
                device=device,
                dtype=dtype,
            )
            if self.stage_select_mode == "relu"
            else None
        )
        self.compression_head = nn.Linear(
            hidden_dim,
            3,
            device=device,
            dtype=dtype,
        )
        self.encoder_depth_proj = nn.Linear(
            condition_dim + feature_dim * 2 + len(self.resolutions) * 2 + 2,
            hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.encoder_depth_stage_selection_proj = (
            nn.Linear(
                len(self.resolutions) * 2 + 1,
                hidden_dim,
                device=device,
                dtype=dtype,
            )
            if self.stage_select_mode == "relu"
            else None
        )
        self.encoder_depth_head = nn.Linear(
            hidden_dim,
            3,
            device=device,
            dtype=dtype,
        )
        self.channel_gate_head = (
            nn.Linear(hidden_dim, feature_dim, device=device, dtype=dtype)
            if self.use_channel_gate
            else None
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.scale_prior_proj.weight)
        nn.init.zeros_(self.scale_prior_proj.bias)
        nn.init.xavier_uniform_(self.stage_feature_proj.weight)
        nn.init.zeros_(self.stage_feature_proj.bias)
        nn.init.xavier_uniform_(self.stage_condition_proj.weight)
        nn.init.zeros_(self.stage_condition_proj.bias)
        nn.init.xavier_uniform_(self.compression_proj.weight)
        nn.init.zeros_(self.compression_proj.bias)
        if self.compression_stage_selection_proj is not None:
            nn.init.xavier_uniform_(self.compression_stage_selection_proj.weight)
            nn.init.zeros_(self.compression_stage_selection_proj.bias)
        nn.init.xavier_uniform_(self.encoder_depth_proj.weight)
        nn.init.zeros_(self.encoder_depth_proj.bias)
        if self.encoder_depth_stage_selection_proj is not None:
            nn.init.xavier_uniform_(self.encoder_depth_stage_selection_proj.weight)
            nn.init.zeros_(self.encoder_depth_stage_selection_proj.bias)
        nn.init.normal_(self.scale_prior_head.weight, std=1e-3)
        nn.init.zeros_(self.scale_prior_head.bias)
        nn.init.normal_(self.stage_score_head.weight, std=1e-3)
        nn.init.zeros_(self.stage_score_head.bias)
        nn.init.normal_(self.compression_head.weight, std=1e-3)
        nn.init.normal_(self.encoder_depth_head.weight, std=1e-3)
        with torch.no_grad():
            self.compression_head.bias.copy_(
                torch.tensor(
                    [-2.0, 2.0, -2.0],
                    device=self.compression_head.bias.device,
                    dtype=self.compression_head.bias.dtype,
                )
            )
            self.encoder_depth_head.bias.copy_(
                torch.tensor(
                    [-2.0, 2.0, -2.0],
                    device=self.encoder_depth_head.bias.device,
                    dtype=self.encoder_depth_head.bias.dtype,
                )
            )
        if self.channel_gate_head is not None:
            nn.init.normal_(self.channel_gate_head.weight, std=1e-3)
            nn.init.zeros_(self.channel_gate_head.bias)

    @staticmethod
    def _straight_through_topk(logits, top_k):
        probabilities = torch.softmax(logits, dim=-1)
        k = min(max(1, int(top_k)), logits.shape[-1])
        if k < logits.shape[-1]:
            topk_indices = torch.topk(logits, k=k, dim=-1).indices
            mask = torch.zeros_like(logits, dtype=torch.bool)
            mask.scatter_(
                dim=-1,
                index=topk_indices,
                src=torch.ones_like(topk_indices, dtype=torch.bool),
            )
        else:
            mask = torch.ones_like(logits, dtype=torch.bool)
        hard_weights = mask.to(dtype=probabilities.dtype) / float(k)
        weights = hard_weights + probabilities - probabilities.detach()
        return weights, probabilities, mask, k

    def _balance_selection_mask(self, logits, mask):
        if self.stage_balance_mode != "batch" or logits.shape[0] <= 1:
            return mask
        batch_size, stage_count = logits.shape
        selected_counts = mask.sum(dim=-1).clamp_min(1).to(torch.long)
        total_slots = int(selected_counts.sum().item())
        if total_slots <= 0 or stage_count <= 1:
            return mask

        detached_logits = logits.detach()
        mean_logits = detached_logits.mean(dim=0)
        stage_priority = torch.argsort(mean_logits, descending=True)
        quotas = torch.full(
            (stage_count,),
            total_slots // stage_count,
            dtype=torch.long,
            device=logits.device,
        )
        remainder = total_slots % stage_count
        if remainder > 0:
            quotas[stage_priority[:remainder]] += 1

        balanced = torch.zeros_like(mask)
        remaining_per_sample = selected_counts.clone()
        remaining_per_stage = quotas.clone()

        for stage_idx in stage_priority.tolist():
            if int(remaining_per_stage[stage_idx].item()) <= 0:
                continue
            sample_priority = torch.argsort(
                detached_logits[:, stage_idx], descending=True
            )
            for sample_idx in sample_priority.tolist():
                if int(remaining_per_stage[stage_idx].item()) <= 0:
                    break
                if int(remaining_per_sample[sample_idx].item()) <= 0:
                    continue
                if bool(balanced[sample_idx, stage_idx].item()):
                    continue
                balanced[sample_idx, stage_idx] = True
                remaining_per_sample[sample_idx] -= 1
                remaining_per_stage[stage_idx] -= 1

        for sample_idx in range(batch_size):
            if int(remaining_per_sample[sample_idx].item()) <= 0:
                continue
            stage_priority_for_sample = torch.argsort(
                detached_logits[sample_idx], descending=True
            )
            for stage_idx in stage_priority_for_sample.tolist():
                if int(remaining_per_sample[sample_idx].item()) <= 0:
                    break
                if bool(balanced[sample_idx, stage_idx].item()):
                    continue
                balanced[sample_idx, stage_idx] = True
                remaining_per_sample[sample_idx] -= 1

        return balanced

    def _selection_logits(self, logits):
        if self.stage_balance_mode == "batch_center" and logits.shape[0] > 1:
            stage_mean = logits.detach().mean(dim=0, keepdim=True)
            global_mean = stage_mean.mean(dim=-1, keepdim=True)
            return logits - stage_mean + global_mean
        if self.stage_balance_mode == "logit_center":
            return logits - logits.mean(dim=-1, keepdim=True)
        return logits

    def _running_probability_buffers(self):
        return (
            self.stage_probability_running_mean,
            self.stage_probability_running_count,
        )

    def _stage_warmup_progress(self):
        if self.stage_select_warmup_steps <= 0:
            return 1.0, 0.0
        progress = min(
            1.0,
            float(self.stage_selection_warmup_updates.item())
            / float(max(1, self.stage_select_warmup_steps)),
        )
        return progress, 1.0 - progress

    def _effective_threshold_margin(self):
        _, remaining = self._stage_warmup_progress()
        if remaining <= 0.0:
            return self.stage_select_threshold_margin
        return (
            self.stage_select_threshold_margin
            + remaining
            * (
                self.stage_select_warmup_threshold_margin
                - self.stage_select_threshold_margin
            )
        )

    def _effective_min_selected(self, min_selected):
        progress, _ = self._stage_warmup_progress()
        effective = int(min_selected)
        if progress < 1.0 and self.stage_select_warmup_min_selected > 0:
            effective = max(effective, self.stage_select_warmup_min_selected)
        return effective

    def _selection_threshold(self, probabilities, threshold_scope, update_running):
        if (
            self.stage_select_threshold_mode == "cumulative_prob_mean"
            and threshold_scope == "stage"
        ):
            batch_sum = probabilities.detach().float().sum(dim=0)
            batch_count = probabilities.new_tensor(
                float(probabilities.shape[0]),
                dtype=torch.float32,
            )
            if (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
            ):
                torch.distributed.all_reduce(
                    batch_sum,
                    op=torch.distributed.ReduceOp.SUM,
                )
                torch.distributed.all_reduce(
                    batch_count,
                    op=torch.distributed.ReduceOp.SUM,
                )
            batch_mean = batch_sum / batch_count.clamp_min(1.0)
            running_mean, running_count = self._running_probability_buffers()
            with torch.no_grad():
                if update_running:
                    total_count = running_count + batch_count.to(running_count)
                    updated_mean = (
                        running_mean * running_count
                        + batch_sum.to(running_mean)
                    ) / total_count.clamp_min(1.0)
                    running_mean.copy_(updated_mean)
                    running_count.copy_(total_count)
                    threshold_values = updated_mean
                elif float(running_count.item()) > 0.0:
                    threshold_values = running_mean
                else:
                    threshold_values = batch_mean.to(running_mean)
                threshold_margin = self._effective_threshold_margin()
                if threshold_margin > 0.0:
                    threshold_values = (
                        threshold_values - threshold_margin
                    ).clamp_min(0.0)
                if update_running and self.stage_select_warmup_steps > 0:
                    self.stage_selection_warmup_updates.add_(1.0)
            return threshold_values.to(dtype=probabilities.dtype).view(1, -1)
        fixed_threshold = (
            0.5
            if self.stage_select_threshold_mode == "cumulative_prob_mean"
            else float(self.stage_select_threshold)
        )
        return probabilities.new_full(
            (probabilities.shape[0], 1),
            fixed_threshold,
        )

    def _selection_scores(
        self,
        selection_logits,
        threshold,
        threshold_scope,
    ):
        if (
            self.stage_select_threshold_mode != "cumulative_prob_mean"
            or threshold_scope != "stage"
        ):
            return selection_logits
        threshold_logits = torch.logit(
            threshold.detach().float().clamp(1e-4, 1.0 - 1e-4)
        ).to(dtype=selection_logits.dtype)
        return selection_logits - threshold_logits

    def _relu_selection_scores(self, selection_logits, threshold, threshold_scope):
        if (
            self.stage_select_threshold_mode == "cumulative_prob_mean"
            and threshold_scope == "stage"
        ):
            return self._selection_scores(
                selection_logits,
                threshold,
                threshold_scope,
            )
        threshold_values = threshold.to(dtype=selection_logits.dtype)
        if threshold_values.shape[-1] == 1:
            threshold_values = threshold_values.expand_as(selection_logits)
        if self.stage_select_threshold_mode == "fixed":
            threshold_values = torch.where(
                (threshold_values > 0.0) & (threshold_values < 1.0),
                torch.logit(
                    threshold_values.float().clamp(1e-4, 1.0 - 1e-4)
                ).to(dtype=selection_logits.dtype),
                threshold_values,
            )
        return selection_logits - threshold_values

    def _straight_through_adaptive(self, logits, min_selected, threshold_scope):
        selection_logits = self._selection_logits(logits)
        raw_probabilities = torch.sigmoid(selection_logits)
        threshold = self._selection_threshold(
            raw_probabilities,
            threshold_scope,
            update_running=True,
        )
        probabilities = raw_probabilities
        selection_scores = self._selection_scores(
            selection_logits,
            threshold,
            threshold_scope,
        )
        mask = probabilities > threshold
        min_selected = self._effective_min_selected(min_selected)
        min_selected = min(max(1, int(min_selected)), logits.shape[-1])
        selected_counts = mask.sum(dim=-1, keepdim=True)
        if min_selected > 0:
            fallback_indices = torch.topk(
                selection_scores,
                k=min_selected,
                dim=-1,
            ).indices
            fallback_mask = torch.zeros_like(mask)
            fallback_mask.scatter_(
                dim=-1,
                index=fallback_indices,
                src=torch.ones_like(fallback_indices, dtype=torch.bool),
            )
            mask = torch.where(selected_counts < min_selected, fallback_mask, mask)
            selected_counts = mask.sum(dim=-1, keepdim=True)
        mask = self._balance_selection_mask(logits, mask)
        selected_counts = mask.sum(dim=-1, keepdim=True)
        selected_counts = selected_counts.clamp_min(1)
        hard_weights = mask.to(dtype=probabilities.dtype) / selected_counts.to(
            dtype=probabilities.dtype
        )
        soft_denominator = probabilities.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        soft_weights = probabilities / soft_denominator
        weights = hard_weights + soft_weights - soft_weights.detach()
        return (
            weights,
            probabilities,
            raw_probabilities,
            mask,
            selected_counts,
            threshold,
        )

    def _straight_through_adaptive_topk(
        self,
        logits,
        min_selected,
        max_selected,
        threshold_scope,
    ):
        selection_logits = self._selection_logits(logits)
        raw_probabilities = torch.sigmoid(selection_logits)
        stage_count = selection_logits.shape[-1]
        min_selected = self._effective_min_selected(min_selected)
        min_selected = min(max(1, int(min_selected)), stage_count)
        max_selected = min(max(min_selected, int(max_selected)), stage_count)
        threshold = self._selection_threshold(
            raw_probabilities,
            threshold_scope,
            update_running=True,
        )
        probabilities = raw_probabilities
        selection_scores = self._selection_scores(
            selection_logits,
            threshold,
            threshold_scope,
        )
        sorted_indices = torch.argsort(selection_scores, dim=-1, descending=True)
        ranks = torch.empty_like(sorted_indices)
        rank_values = torch.arange(
            stage_count,
            device=logits.device,
        ).view(1, -1).expand_as(sorted_indices)
        ranks.scatter_(dim=-1, index=sorted_indices, src=rank_values)

        count_mask = probabilities > threshold
        selected_counts = count_mask.sum(
            dim=-1,
            keepdim=True,
        )

        if (
            self.stage_select_threshold_mode == "cumulative_prob_mean"
            and threshold_scope == "stage"
        ):
            mask = count_mask
            if min_selected > 0:
                fallback_mask = ranks < min_selected
                mask = torch.where(
                    selected_counts < min_selected,
                    fallback_mask,
                    mask,
                )
                selected_counts = mask.sum(dim=-1, keepdim=True)
            if max_selected < stage_count:
                topk_mask = ranks < max_selected
                mask = torch.where(
                    selected_counts > max_selected,
                    topk_mask,
                    mask,
                )
            mask = self._balance_selection_mask(logits, mask)
            selected_counts = mask.sum(dim=-1, keepdim=True).clamp_min(1)
            hard_weights = mask.to(dtype=probabilities.dtype) / selected_counts.to(
                dtype=probabilities.dtype
            )
            soft_denominator = probabilities.sum(
                dim=-1,
                keepdim=True,
            ).clamp_min(1e-6)
            soft_weights = probabilities / soft_denominator
            weights = hard_weights + soft_weights - soft_weights.detach()
            return (
                weights,
                probabilities,
                raw_probabilities,
                mask,
                selected_counts,
                threshold,
            )

        selected_counts = selected_counts.clamp(
            min=min_selected,
            max=max_selected,
        )
        mask = ranks < selected_counts
        mask = self._balance_selection_mask(logits, mask)
        selected_counts = mask.sum(dim=-1, keepdim=True).clamp_min(1)
        hard_weights = mask.to(dtype=probabilities.dtype) / selected_counts.to(
            dtype=probabilities.dtype
        )
        soft_denominator = probabilities.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        soft_weights = probabilities / soft_denominator
        weights = hard_weights + soft_weights - soft_weights.detach()
        return (
            weights,
            probabilities,
            raw_probabilities,
            mask,
            selected_counts,
            threshold,
        )

    def _straight_through_relu(self, logits, min_selected, threshold_scope):
        selection_logits = self._selection_logits(logits)
        raw_probabilities = torch.sigmoid(selection_logits)
        threshold = self._selection_threshold(
            raw_probabilities,
            threshold_scope,
            update_running=True,
        )
        selection_scores = self._relu_selection_scores(
            selection_logits,
            threshold,
            threshold_scope,
        )
        relu_scores = F.relu(selection_scores)
        mask = relu_scores > 0
        stage_count = logits.shape[-1]
        min_selected = self._effective_min_selected(min_selected)
        min_selected = min(max(1, int(min_selected)), stage_count)
        selected_counts = mask.sum(dim=-1, keepdim=True)
        if min_selected > 0:
            fallback_indices = torch.topk(
                selection_scores,
                k=min_selected,
                dim=-1,
            ).indices
            fallback_mask = torch.zeros_like(mask)
            fallback_mask.scatter_(
                dim=-1,
                index=fallback_indices,
                src=torch.ones_like(fallback_indices, dtype=torch.bool),
            )
            mask = torch.where(selected_counts < min_selected, fallback_mask, mask)
        mask = self._balance_selection_mask(logits, mask)
        selected_counts = mask.sum(dim=-1, keepdim=True).clamp_min(1)

        selected_relu_scores = torch.where(
            mask,
            relu_scores,
            torch.zeros_like(relu_scores),
        )
        relu_sum = selected_relu_scores.sum(dim=-1, keepdim=True)
        positive_selected = (selected_relu_scores > 0).sum(
            dim=-1,
            keepdim=True,
        )
        equal_weights = mask.to(dtype=relu_scores.dtype) / selected_counts.to(
            dtype=relu_scores.dtype
        )
        relu_weights = selected_relu_scores / relu_sum.clamp_min(1e-6)
        use_relu_weights = (relu_sum > 0) & (positive_selected == selected_counts)
        hard_weights = torch.where(use_relu_weights, relu_weights, equal_weights)

        soft_relu_sum = relu_scores.sum(dim=-1, keepdim=True)
        soft_relu_weights = relu_scores / soft_relu_sum.clamp_min(1e-6)
        softmax_weights = torch.softmax(selection_logits, dim=-1)
        soft_weights = torch.where(
            soft_relu_sum > 0,
            soft_relu_weights,
            softmax_weights,
        )
        weights = hard_weights + soft_weights - soft_weights.detach()
        probabilities = soft_weights
        return (
            weights,
            probabilities,
            raw_probabilities,
            mask,
            selected_counts,
            threshold,
            relu_scores,
        )

    def _select_stage_weights(self, logits, threshold_scope="stage"):
        if self.stage_select_mode in {"adaptive", "adaptive_topk", "relu"}:
            if self.stage_select_mode == "adaptive_topk":
                (
                    weights,
                    probabilities,
                    raw_probabilities,
                    mask,
                    selected_counts,
                    threshold,
                ) = (
                    self._straight_through_adaptive_topk(
                        logits,
                        self.stage_min_selected,
                        self.top_k,
                        threshold_scope,
                    )
                )
                top_k = min(max(self.stage_min_selected, self.top_k), logits.shape[-1])
                activations = None
            elif self.stage_select_mode == "relu":
                (
                    weights,
                    probabilities,
                    raw_probabilities,
                    mask,
                    selected_counts,
                    threshold,
                    activations,
                ) = (
                    self._straight_through_relu(
                        logits,
                        self.stage_min_selected,
                        threshold_scope,
                    )
                )
                top_k = 0
            else:
                (
                    weights,
                    probabilities,
                    raw_probabilities,
                    mask,
                    selected_counts,
                    threshold,
                ) = (
                    self._straight_through_adaptive(
                        logits,
                        self.stage_min_selected,
                        threshold_scope,
                    )
                )
                top_k = 0
                activations = None
            if self.stage_select_mode == "relu":
                entropy = (
                    -(probabilities * probabilities.clamp_min(1e-8).log())
                    .sum(dim=-1)
                    .mean()
                    .detach()
                )
            else:
                entropy = (
                    -(
                        probabilities * probabilities.clamp_min(1e-8).log()
                        + (1.0 - probabilities)
                        * (1.0 - probabilities).clamp_min(1e-8).log()
                    )
                    .sum(dim=-1)
                    .mean()
                    .detach()
                )
            threshold_mean = threshold.float().mean().detach()
            threshold_values = (
                threshold.expand_as(probabilities).float().mean(dim=0).detach()
            )
            selection = {
                "weights": weights,
                "probabilities": probabilities,
                "raw_probabilities": raw_probabilities,
                "mask": mask,
                "top_k": int(top_k),
                "threshold_mean": threshold_mean,
                "threshold_values": threshold_values,
                "selected_count_mean": selected_counts.float().mean().detach(),
                "selected_count_min": selected_counts.float().amin().detach(),
                "selected_count_max": selected_counts.float().amax().detach(),
                "entropy": entropy,
            }
            if activations is not None:
                selection["activations"] = activations
            return selection
        weights, probabilities, mask, k = self._straight_through_topk(
            logits,
            self.top_k,
        )
        mask = self._balance_selection_mask(logits, mask)
        selected_counts = mask.sum(dim=-1, keepdim=True).clamp_min(1)
        hard_weights = mask.to(dtype=probabilities.dtype) / selected_counts.to(
            dtype=probabilities.dtype
        )
        weights = hard_weights + probabilities - probabilities.detach()
        entropy = (
            -(probabilities * probabilities.clamp_min(1e-8).log())
            .sum(dim=-1)
            .mean()
            .detach()
        )
        return {
            "weights": weights,
            "probabilities": probabilities,
            "raw_probabilities": probabilities,
            "mask": mask,
            "top_k": int(k),
            "threshold_mean": logits.new_tensor(float(self.stage_select_threshold)),
            "threshold_values": logits.new_full(
                (logits.shape[-1],),
                float(self.stage_select_threshold),
            ),
            "selected_count_mean": selected_counts.float().mean().detach(),
            "selected_count_min": selected_counts.float().amin().detach(),
            "selected_count_max": selected_counts.float().amax().detach(),
            "entropy": entropy,
        }

    def _summarize_map(self, stage_map):
        summary_mean = stage_map.mean(dim=(1, 2))
        summary_std = stage_map.float().std(dim=(1, 2), unbiased=False).to(stage_map)
        return self.summary_norm(torch.cat([summary_mean, summary_std], dim=-1))

    def compute_scale_prior(self, condition):
        condition_summary = self.condition_norm(condition)
        hidden = F.gelu(self.scale_prior_proj(condition_summary))
        logits = self.scale_prior_head(hidden)
        selection = self._select_stage_weights(logits, threshold_scope="prior")
        weights = selection["weights"]
        probabilities = selection["probabilities"]
        mask = selection["mask"]
        activations = selection.get("activations")
        stats = {
            "top_k": int(selection["top_k"]),
            "stage_select_mode": self.stage_select_mode,
            "stage_balance_mode": self.stage_balance_mode,
            "stage_select_threshold": float(self.stage_select_threshold),
            "stage_select_threshold_mode": self.stage_select_threshold_mode,
            "stage_select_threshold_margin": float(
                self.stage_select_threshold_margin
            ),
            "stage_select_warmup_steps": int(self.stage_select_warmup_steps),
            "stage_select_warmup_min_selected": int(
                self.stage_select_warmup_min_selected
            ),
            "stage_select_warmup_threshold_margin": float(
                self.stage_select_warmup_threshold_margin
            ),
            "stage_select_warmup_updates": (
                self.stage_selection_warmup_updates.detach().clone()
            ),
            "stage_select_threshold_mean": selection["threshold_mean"],
            "stage_min_selected": int(self.stage_min_selected),
            "selected_count_mean": selection["selected_count_mean"],
            "selected_count_min": selection["selected_count_min"],
            "selected_count_max": selection["selected_count_max"],
            "resolutions": list(self.resolutions),
            "prior_logits": {
                resolution: logits[:, idx].mean().detach()
                for idx, resolution in enumerate(self.resolutions)
            },
            "prior_probabilities": {
                resolution: probabilities[:, idx].mean().detach()
                for idx, resolution in enumerate(self.resolutions)
            },
            "prior_thresholds": {
                resolution: selection["threshold_values"][idx]
                for idx, resolution in enumerate(self.resolutions)
            },
            "prior_selected_fractions": {
                resolution: mask[:, idx].float().mean().detach()
                for idx, resolution in enumerate(self.resolutions)
            },
            "prior_weights": {
                resolution: weights[:, idx].mean().detach()
                for idx, resolution in enumerate(self.resolutions)
            },
            "prior_entropy": selection["entropy"],
        }
        if activations is not None:
            stats["prior_activations"] = {
                resolution: activations[:, idx].mean().detach()
                for idx, resolution in enumerate(self.resolutions)
            }
        if not bool(getattr(self, "collect_runtime_stats", True)):
            stats = {
                "top_k": int(selection["top_k"]),
                "stage_select_mode": self.stage_select_mode,
                "stage_balance_mode": self.stage_balance_mode,
                "prior_entropy": selection["entropy"],
            }
        return {
            "logits": logits,
            "weights": weights,
            "probabilities": probabilities,
            "mask": mask,
            "activations": activations,
            "top_k": selection["top_k"],
            "stage_select_mode": self.stage_select_mode,
            "stats": stats,
        }

    def _stage_selection_context(self, scale_prior):
        selected_mask = scale_prior["mask"].to(dtype=scale_prior["weights"].dtype)
        selected_count = selected_mask.sum(dim=-1, keepdim=True) / float(
            max(1, len(self.resolutions))
        )
        return torch.cat(
            [
                scale_prior["weights"],
                selected_mask,
                selected_count,
            ],
            dim=-1,
        )

    def _zero_map_summary(self, condition):
        return condition.new_zeros((condition.shape[0], self.feature_dim * 2))

    def _compression_from_summary(
        self,
        condition,
        map_summary,
        output_resolution,
        encoder_depth,
        scale_prior,
    ):
        condition_summary = self.condition_norm(condition)
        batch_size = condition.shape[0]
        resolution_feature = condition.new_full(
            (batch_size, 1),
            float(output_resolution) / float(max(1, self.max_resolution)),
        )
        depth_feature = condition.new_full(
            (batch_size, 1),
            float(encoder_depth) / 16.0,
        )
        controller_input = torch.cat(
            [
                condition_summary,
                map_summary,
                scale_prior["weights"],
                scale_prior["probabilities"],
                resolution_feature,
                depth_feature,
            ],
            dim=-1,
        )
        hidden_pre_activation = self.compression_proj(controller_input)
        uses_stage_selection_context = self.stage_select_mode == "relu"
        if uses_stage_selection_context:
            stage_selection_context = self._stage_selection_context(scale_prior).to(
                dtype=hidden_pre_activation.dtype
            )
            hidden_pre_activation = (
                hidden_pre_activation
                + self.compression_stage_selection_proj(stage_selection_context)
            )
        hidden = F.gelu(hidden_pre_activation)
        logits = self.compression_head(hidden)
        channel_gate = None
        gate_stats = {}
        if self.channel_gate_head is not None:
            channel_delta = torch.tanh(self.channel_gate_head(hidden))
            channel_gate = 1.0 + self.channel_gate_scale * channel_delta
            if bool(getattr(self, "collect_runtime_stats", True)):
                gate_stats = {
                    "integrated_channel_gate_mean": channel_gate.mean().detach(),
                    "integrated_channel_gate_std": channel_gate.std(unbiased=False).detach(),
                }
        if not bool(getattr(self, "collect_runtime_stats", True)):
            return {
                "logits": logits,
                "channel_gate": channel_gate,
                "stats": {"uses_integrated_controller": 1.0},
            }
        stats = {
            "uses_integrated_controller": 1.0,
            "integrated_output_resolution": float(output_resolution),
            "integrated_encoder_depth": float(encoder_depth),
            "integrated_scale_prior_entropy": scale_prior["stats"]["prior_entropy"],
            "integrated_uses_stage_selection_context": float(
                uses_stage_selection_context
            ),
            "integrated_scale_prior_selected_count": (
                scale_prior["mask"].float().sum(dim=-1).mean().detach()
            ),
        }
        stats.update(gate_stats)
        for resolution in self.resolutions:
            idx = self.resolution_to_index[resolution]
            stats[f"integrated_scale_{resolution}_prior_weight"] = (
                scale_prior["weights"][:, idx].mean().detach()
            )
            stats[f"integrated_scale_{resolution}_prior_prob"] = (
                scale_prior["probabilities"][:, idx].mean().detach()
            )
            stats[f"integrated_scale_{resolution}_prior_selected"] = (
                scale_prior["mask"][:, idx].float().mean().detach()
            )
        return {
            "logits": logits,
            "channel_gate": channel_gate,
            "stats": stats,
        }

    def compute_compression(
        self,
        condition,
        context_map,
        output_resolution,
        encoder_depth,
        scale_prior,
    ):
        if scale_prior is None:
            scale_prior = self.compute_scale_prior(condition)
        return self._compression_from_summary(
            condition,
            self._summarize_map(context_map),
            output_resolution,
            encoder_depth,
            scale_prior,
        )

    def compute_upfront_compression(
        self,
        condition,
        output_resolution,
        encoder_depth,
        scale_prior,
        map_summary=None,
    ):
        if scale_prior is None:
            scale_prior = self.compute_scale_prior(condition)
        if map_summary is None:
            map_summary = self._zero_map_summary(condition)
        result = self._compression_from_summary(
            condition,
            map_summary,
            output_resolution,
            encoder_depth,
            scale_prior,
        )
        if bool(getattr(self, "collect_runtime_stats", True)):
            result["stats"] = dict(result["stats"])
            result["stats"]["uses_upfront_encoder_routing_plan"] = 1.0
        return result

    def _encoder_depth_from_summary(
        self,
        condition,
        map_summary,
        resolution,
        base_depth,
        scale_prior,
        cmr_logits=None,
        cmr_to_edr_scale=0.0,
    ):
        condition_summary = self.condition_norm(condition)
        batch_size = condition.shape[0]
        resolution_feature = condition.new_full(
            (batch_size, 1),
            float(resolution) / float(max(1, self.max_resolution)),
        )
        depth_feature = condition.new_full(
            (batch_size, 1),
            float(base_depth) / 16.0,
        )
        controller_input = torch.cat(
            [
                condition_summary,
                map_summary,
                scale_prior["weights"],
                scale_prior["probabilities"],
                resolution_feature,
                depth_feature,
            ],
            dim=-1,
        )
        hidden_pre_activation = self.encoder_depth_proj(controller_input)
        uses_stage_selection_context = self.stage_select_mode == "relu"
        if uses_stage_selection_context:
            stage_selection_context = self._stage_selection_context(scale_prior).to(
                dtype=hidden_pre_activation.dtype
            )
            hidden_pre_activation = (
                hidden_pre_activation
                + self.encoder_depth_stage_selection_proj(stage_selection_context)
            )
        hidden = F.gelu(hidden_pre_activation)
        logits = self.encoder_depth_head(hidden)
        if cmr_logits is not None and float(cmr_to_edr_scale) != 0.0:
            logits = logits + float(cmr_to_edr_scale) * cmr_logits.to(dtype=logits.dtype)
        if not bool(getattr(self, "collect_runtime_stats", True)):
            return {"logits": logits, "stats": {"uses_integrated_controller": 1.0}}
        stats = {
            "uses_integrated_controller": 1.0,
            "integrated_depth_resolution": float(resolution),
            "integrated_depth_base_depth": float(base_depth),
            "integrated_depth_scale_prior_entropy": scale_prior["stats"]["prior_entropy"],
            "integrated_depth_uses_stage_selection_context": float(
                uses_stage_selection_context
            ),
            "integrated_depth_scale_prior_selected_count": (
                scale_prior["mask"].float().sum(dim=-1).mean().detach()
            ),
            "integrated_depth_uses_cmr_context": float(cmr_logits is not None),
            "integrated_depth_cmr_context_scale": float(cmr_to_edr_scale),
        }
        for stage_resolution in self.resolutions:
            idx = self.resolution_to_index[stage_resolution]
            stats[f"integrated_depth_scale_{stage_resolution}_prior_weight"] = (
                scale_prior["weights"][:, idx].mean().detach()
            )
            stats[f"integrated_depth_scale_{stage_resolution}_prior_prob"] = (
                scale_prior["probabilities"][:, idx].mean().detach()
            )
            stats[f"integrated_depth_scale_{stage_resolution}_prior_selected"] = (
                scale_prior["mask"][:, idx].float().mean().detach()
            )
        return {"logits": logits, "stats": stats}

    def compute_encoder_depth(
        self,
        condition,
        context_map,
        resolution,
        base_depth,
        scale_prior,
    ):
        if scale_prior is None:
            scale_prior = self.compute_scale_prior(condition)
        return self._encoder_depth_from_summary(
            condition,
            self._summarize_map(context_map),
            resolution,
            base_depth,
            scale_prior,
        )

    def compute_upfront_encoder_depth(
        self,
        condition,
        resolution,
        base_depth,
        scale_prior,
        cmr_logits=None,
        cmr_to_edr_scale=0.0,
        map_summary=None,
    ):
        if scale_prior is None:
            scale_prior = self.compute_scale_prior(condition)
        if map_summary is None:
            map_summary = self._zero_map_summary(condition)
        result = self._encoder_depth_from_summary(
            condition,
            map_summary,
            resolution,
            base_depth,
            scale_prior,
            cmr_logits=cmr_logits,
            cmr_to_edr_scale=cmr_to_edr_scale,
        )
        if bool(getattr(self, "collect_runtime_stats", True)):
            result["stats"] = dict(result["stats"])
            result["stats"]["uses_upfront_encoder_routing_plan"] = 1.0
        return result

    def compute_upfront_encoder_routing_plan(
        self,
        condition,
        scale_prior,
        compression_specs,
        encoder_depth_specs,
        cmr_to_edr_scale=0.0,
        context_map=None,
    ):
        map_summary = (
            self._zero_map_summary(condition)
            if context_map is None
            else self._summarize_map(context_map)
        )
        compression = {}
        for resolution, base_depth in compression_specs:
            compression[int(resolution)] = self.compute_upfront_compression(
                condition,
                int(resolution),
                int(base_depth),
                scale_prior,
                map_summary=map_summary,
            )
        encoder_depth = {}
        for resolution, base_depth in encoder_depth_specs:
            cmr = compression.get(int(resolution))
            encoder_depth[int(resolution)] = self.compute_upfront_encoder_depth(
                condition,
                int(resolution),
                int(base_depth),
                scale_prior,
                cmr_logits=None if cmr is None else cmr["logits"],
                cmr_to_edr_scale=cmr_to_edr_scale,
                map_summary=map_summary,
            )
        return {
            "compression": compression,
            "encoder_depth": encoder_depth,
        }

    def compute_stage_weights(self, condition, skip_maps, scale_prior):
        available = [
            resolution for resolution in self.resolutions if resolution in skip_maps
        ]
        if not available:
            return {}, {}
        if scale_prior is None:
            scale_prior = self.compute_scale_prior(condition)
        condition_summary = self.condition_norm(condition)
        prior_weights = scale_prior["weights"]
        prior_probabilities = scale_prior["probabilities"]
        if not self.stage_use_scale_prior_context:
            prior_weights = torch.zeros_like(prior_weights)
            prior_probabilities = torch.zeros_like(prior_probabilities)
        stage_condition = torch.cat(
            [
                condition_summary,
                prior_weights,
                prior_probabilities,
            ],
            dim=-1,
        )
        stage_condition_hidden = self.stage_condition_proj(stage_condition)
        raw_logits = []
        for resolution in available:
            feature_hidden = self.stage_feature_proj(
                self._summarize_map(skip_maps[resolution])
            )
            feature_logit = self.stage_score_head(
                F.gelu(stage_condition_hidden + feature_hidden)
            )
            if self.stage_use_scale_prior_context:
                idx = self.resolution_to_index[resolution]
                feature_logit = feature_logit + scale_prior["logits"][:, idx : idx + 1]
            raw_logits.append(feature_logit)
        raw_logits = torch.cat(raw_logits, dim=-1)
        selection = self._select_stage_weights(raw_logits, threshold_scope="stage")
        weights = selection["weights"]
        probabilities = selection["probabilities"]
        raw_probabilities = selection["raw_probabilities"]
        activations = selection.get("activations")
        mask = selection["mask"]
        weight_map = {
            resolution: weights[:, idx].view(-1, 1, 1, 1)
            for idx, resolution in enumerate(available)
        }
        if not bool(getattr(self, "collect_runtime_stats", True)):
            return weight_map, {"enabled": True, "uses_integrated_controller": 1.0}
        stats = {
            "enabled": True,
            "uses_integrated_controller": 1.0,
            "top_k": int(selection["top_k"]),
            "stage_select_mode": self.stage_select_mode,
            "stage_balance_mode": self.stage_balance_mode,
            "stage_use_scale_prior_context": self.stage_use_scale_prior_context,
            "stage_select_threshold": float(self.stage_select_threshold),
            "stage_select_threshold_mode": self.stage_select_threshold_mode,
            "stage_select_threshold_margin": float(
                self.stage_select_threshold_margin
            ),
            "stage_select_threshold_mean": selection["threshold_mean"],
            "stage_min_selected": int(self.stage_min_selected),
            "selected_count_mean": selection["selected_count_mean"],
            "selected_count_min": selection["selected_count_min"],
            "selected_count_max": selection["selected_count_max"],
            "weight_mode": "equal_selection",
            "resolutions": list(available),
            "logits": {
                resolution: raw_logits[:, idx].mean().detach()
                for idx, resolution in enumerate(available)
            },
            "probabilities": {
                resolution: probabilities[:, idx].mean().detach()
                for idx, resolution in enumerate(available)
            },
            "raw_probabilities": {
                resolution: raw_probabilities[:, idx].mean().detach()
                for idx, resolution in enumerate(available)
            },
            "thresholds": {
                resolution: selection["threshold_values"][idx]
                for idx, resolution in enumerate(available)
            },
            "selected_fractions": {
                resolution: mask[:, idx].float().mean().detach()
                for idx, resolution in enumerate(available)
            },
            "weights": {
                resolution: weights[:, idx].mean().detach()
                for idx, resolution in enumerate(available)
            },
            "max_weight": weights.max().detach(),
            "min_weight": weights.min().detach(),
            "entropy": selection["entropy"],
            "prior_entropy": scale_prior["stats"]["prior_entropy"],
            "prior_probabilities": scale_prior["stats"]["prior_probabilities"],
            "prior_selected_fractions": scale_prior["stats"][
                "prior_selected_fractions"
            ],
            "prior_weights": scale_prior["stats"]["prior_weights"],
        }
        if activations is not None:
            stats["activations"] = {
                resolution: activations[:, idx].mean().detach()
                for idx, resolution in enumerate(available)
            }
        return weight_map, stats

class RoutedMambaSizeProcessor(nn.Module):
    def __init__(
        self,
        dim,
        resolution,
        preset_specs,
        has_text,
        ssm_cfg,
        norm_epsilon,
        rms_norm,
        residual_in_fp32,
        fused_add_norm,
        drop_path_rate,
        scan_type,
        processor_scan_type,
        processor_window_size,
        processor_shift_size,
        router_top_k,
        router_weight_mode,
        use_jit,
        use_checkpoint,
        device,
        dtype,
    ):
        super().__init__()
        self.dim = int(dim)
        self.resolution = int(resolution)
        self.preset_names = []
        self.router_top_k = int(router_top_k)
        self.router_weight_mode = str(router_weight_mode).strip().lower()
        if self.router_weight_mode in {"prob", "probability", "weighted"}:
            self.router_weight_mode = "selection"
        elif self.router_weight_mode in {"selection", "mask", "hard"}:
            self.router_weight_mode = "selection"
        else:
            raise ValueError(
                "mamba size router weight_mode must be 'selection', "
                f"got {router_weight_mode!r}"
            )
        self.routers = FactorizedRouterMLP(
            dim,
            dim,
            len(preset_specs),
            device,
            dtype,
        )
        self.experts = nn.ModuleList()
        self.input_projs = nn.ModuleList()
        self.output_projs = nn.ModuleList()
        self.condition_projs = nn.ModuleList()
        self.text_projs = nn.ModuleList()
        processor_cls = (
            MapWindowMambaResidualProcessor
            if int(processor_window_size) > 0
            else MapMambaResidualProcessor
        )
        for name, depth, dim_multiplier in preset_specs:
            internal_dim = round_dim_to_multiple(dim * dim_multiplier)
            self.preset_names.append(str(name))
            self.input_projs.append(
                nn.Identity()
                if internal_dim == dim
                else nn.Linear(dim, internal_dim, device=device, dtype=dtype)
            )
            self.condition_projs.append(
                nn.Identity()
                if internal_dim == dim
                else nn.Linear(dim, internal_dim, device=device, dtype=dtype)
            )
            self.text_projs.append(
                nn.Identity()
                if internal_dim == dim
                else nn.Linear(dim, internal_dim, device=device, dtype=dtype)
            )
            processor_kwargs = dict(
                dim=internal_dim,
                depth=depth,
                resolution=resolution,
                has_text=has_text,
                ssm_cfg=ssm_cfg,
                norm_epsilon=norm_epsilon,
                rms_norm=rms_norm,
                residual_in_fp32=residual_in_fp32,
                fused_add_norm=fused_add_norm,
                drop_path_values=torch.linspace(0, drop_path_rate, depth).tolist(),
                scan_type=processor_scan_type if processor_scan_type else scan_type,
                use_jit=use_jit,
                use_checkpoint=use_checkpoint,
                device=device,
                dtype=dtype,
            )
            if processor_cls is MapWindowMambaResidualProcessor:
                processor_kwargs.update(
                    window_size=int(processor_window_size),
                    shift_size=int(processor_shift_size),
                )
            self.experts.append(processor_cls(**processor_kwargs))
            self.output_projs.append(
                nn.Identity()
                if internal_dim == dim
                else nn.Linear(internal_dim, dim, device=device, dtype=dtype)
            )
        if "base" in self.preset_names:
            base_idx = self.preset_names.index("base")
            with torch.no_grad():
                self.routers.output_proj.bias.fill_(-2.0)
                self.routers.output_proj.bias[base_idx] = 2.0

    def forward(
        self,
        context_map,
        c,
        text=None,
        t=None,
        dsde_v3_external_logits=None,
        dsde_v3_external_stats=None,
    ):
        logits = self.routers(c, context_map)
        probabilities = torch.softmax(logits, dim=-1)
        k = 1
        selected_indices = torch.argmax(logits, dim=-1)
        mask = F.one_hot(selected_indices, num_classes=probabilities.shape[-1]).to(
            dtype=torch.bool
        )
        hard_weights = mask.to(dtype=probabilities.dtype)
        # Sparse top-1 routing: only the selected preset expert is executed for
        # each sample. The straight-through weight keeps router gradients while
        # the forward pass remains a hard one-preset selection.
        router_weights = hard_weights + probabilities - probabilities.detach()
        output = context_map.new_zeros(context_map.shape)
        expert_stats = {}
        for idx, (name, input_proj, condition_proj, text_proj, expert, output_proj) in enumerate(
            zip(
                self.preset_names,
                self.input_projs,
                self.condition_projs,
                self.text_projs,
                self.experts,
                self.output_projs,
            )
        ):
            selected = selected_indices == idx
            if not selected.any():
                expert_stats[name] = {
                    "weight": router_weights[:, idx].mean().detach(),
                    "probability": probabilities[:, idx].mean().detach(),
                    "selected_fraction": selected.float().mean().detach(),
                    "output_norm": context_map.new_tensor(0.0).detach(),
                    "depth": float(len(expert.blocks)),
                    "dim": float(expert.dim),
                }
                continue
            expert_input = input_proj(context_map[selected])
            expert_condition = condition_proj(c[selected])
            expert_text = text_proj(text[selected]) if text is not None else None
            expert_output, stats = expert(
                expert_input,
                expert_condition,
                text=expert_text,
            )
            expert_output = output_proj(expert_output)
            weight = router_weights[selected, idx].to(
                dtype=expert_output.dtype
            ).view(-1, 1, 1, 1)
            output[selected] = (expert_output * weight).to(dtype=output.dtype)
            expert_stats[name] = {
                "weight": router_weights[:, idx].mean().detach(),
                "probability": probabilities[:, idx].mean().detach(),
                "selected_fraction": selected.float().mean().detach(),
                "output_norm": expert_output.norm(dim=-1).mean().detach(),
                "depth": float(len(expert.blocks)),
                "dim": float(expert.dim),
            }
        stats = {
            "resolution": int(self.resolution),
            "uses_mamba_size_router": 1.0,
            "preset_top_k": float(k),
            "preset_weight_mode_selection": float(self.router_weight_mode == "selection"),
            "preset_weights": {
                name: values["weight"] for name, values in expert_stats.items()
            },
            "preset_probabilities": {
                name: values["probability"] for name, values in expert_stats.items()
            },
            "preset_selected_fractions": {
                name: values["selected_fraction"] for name, values in expert_stats.items()
            },
            "preset_output_norms": {
                name: values["output_norm"] for name, values in expert_stats.items()
            },
            "preset_depths": {
                name: values["depth"] for name, values in expert_stats.items()
            },
            "preset_dims": {
                name: values["dim"] for name, values in expert_stats.items()
            },
            "output_norm": output.norm(dim=-1).mean().detach(),
        }
        return output, stats

def _offset_mamba_delta_bias(module, offset):
    """Offset the pre-softplus Delta bias in a copied Mamba block."""
    mixer = getattr(module, "mixer", None)
    if mixer is None:
        raise ValueError("DSDE expects a block with a .mixer Mamba module")
    dt_modules = []
    if hasattr(mixer, "dt_proj"):
        dt_modules.append(mixer.dt_proj)
    if hasattr(mixer, "dt_proj_b"):
        dt_modules.append(mixer.dt_proj_b)
    if hasattr(mixer, "dt_proj_b_list"):
        dt_modules.extend(list(mixer.dt_proj_b_list))
    if not dt_modules:
        raise ValueError("DSDE could not find dt_proj/dt_proj_b Delta bias modules")
    with torch.no_grad():
        for dt_proj in dt_modules:
            bias = getattr(dt_proj, "bias", None)
            if bias is not None:
                bias.add_(float(offset))

def _mamba_retention_score(module):
    mixer = getattr(module, "mixer", None)
    if mixer is None or not hasattr(mixer, "A_log") or not hasattr(mixer, "dt_proj"):
        return None

    def _score(a_log, dt_proj):
        dt = F.softplus(dt_proj.bias.detach().float())
        a = -torch.exp(a_log.detach().float())
        return torch.exp(dt.view(-1, 1) * a).mean()

    scores = [_score(mixer.A_log, mixer.dt_proj)]
    if hasattr(mixer, "A_b_log") and hasattr(mixer, "dt_proj_b"):
        scores.append(_score(mixer.A_b_log, mixer.dt_proj_b))
    if hasattr(mixer, "A_b_log_list") and hasattr(mixer, "dt_proj_b_list"):
        for a_log, dt_proj in zip(mixer.A_b_log_list, mixer.dt_proj_b_list):
            scores.append(_score(a_log, dt_proj))
    return torch.stack(scores).mean()

class RoutedStateMambaBlock(nn.Module):
    """DSDE block: state-decay-initialized Mamba experts with sparse routing."""

    expert_names = ("short", "mid", "long")

    def __init__(
        self,
        base_block,
        dim,
        condition_dim,
        resolution,
        gamma=0.5,
        stage_emb_dim=None,
        warmup_steps=30000,
        balance_loss_weight=0.0,
        random_experts=False,
        sparse_execute=True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.dim = int(dim)
        self.condition_dim = int(condition_dim)
        self.resolution = int(resolution)
        self.gamma = float(gamma)
        self.stage_emb_dim = self.dim if stage_emb_dim is None else int(stage_emb_dim)
        self.warmup_steps = int(warmup_steps)
        self.balance_loss_weight = float(balance_loss_weight)
        self.random_experts = parse_bool_value(random_experts)
        self.sparse_execute = parse_bool_value(sparse_execute)
        self.experts = nn.ModuleDict(
            {name: copy.deepcopy(base_block) for name in self.expert_names}
        )
        if not self.random_experts:
            _offset_mamba_delta_bias(self.experts["short"], self.gamma)
            _offset_mamba_delta_bias(self.experts["long"], -self.gamma)
        factory_kwargs = {"device": device, "dtype": dtype}
        self.stage_embedding = nn.Parameter(
            torch.zeros(1, self.stage_emb_dim, **factory_kwargs)
        )
        self.router = nn.Sequential(
            nn.Linear(
                self.condition_dim + self.stage_emb_dim + self.dim,
                self.dim,
                **factory_kwargs,
            ),
            nn.SiLU(),
            nn.Linear(self.dim, len(self.expert_names), **factory_kwargs),
        )
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.register_buffer(
            "routing_updates",
            torch.zeros((), dtype=torch.long),
            persistent=False,
        )
        self.latest_stats = {}
        self.latest_aux_loss = None

    def _router_outputs(self, x, c):
        pooled = x.mean(dim=1)
        stage_emb = self.stage_embedding.to(dtype=pooled.dtype).expand(
            pooled.shape[0], -1
        )
        router_input = torch.cat([c.to(dtype=pooled.dtype), stage_emb, pooled], dim=-1)
        logits = self.router(router_input)
        probs = torch.softmax(logits, dim=-1)
        selected = torch.argmax(probs, dim=-1)
        selected_mask = F.one_hot(
            selected,
            num_classes=len(self.expert_names),
        ).to(dtype=probs.dtype)
        router_weights = selected_mask + probs - probs.detach()
        return probs, selected, router_weights

    def _run_expert(self, name, x, residual, c, text, inference_params, skip):
        return self.experts[name](
            x,
            residual=residual,
            c=c,
            text=text,
            inference_params=inference_params,
            skip=skip,
        )

    def _balance_loss(self, probs):
        if self.balance_loss_weight <= 0.0:
            return probs.new_tensor(0.0)
        target = probs.new_full(
            (len(self.expert_names),),
            1.0 / float(len(self.expert_names)),
        )
        return self.balance_loss_weight * (probs.mean(dim=0) - target).pow(2).mean()

    def _update_stats(self, probs, selected, warmup_active, aux_loss, t=None):
        self.latest_stats = {
            "uses_dsde_router": 1.0,
            "dsde_resolution": float(self.resolution),
            "dsde_warmup_active": float(warmup_active),
            "dsde_routing_updates": self.routing_updates.detach().float(),
            "dsde_aux_loss": aux_loss.detach(),
        }
        for idx, name in enumerate(self.expert_names):
            self.latest_stats[f"dsde_{name}_selected"] = (
                selected == idx
            ).float().mean().detach()
            self.latest_stats[f"dsde_{name}_prob"] = probs[:, idx].mean().detach()
            score = _mamba_retention_score(self.experts[name])
            if score is not None:
                self.latest_stats[f"dsde_{name}_retention"] = score.detach()
        if t is not None:
            tau = t.detach().float().view(-1)
            if tau.numel() == selected.numel():
                if tau.max() > 1.0:
                    tau = tau / tau.max().clamp_min(1.0)
                timestep_bins = {
                    "late": tau <= (1.0 / 3.0),
                    "mid": (tau > (1.0 / 3.0)) & (tau <= (2.0 / 3.0)),
                    "early": tau > (2.0 / 3.0),
                }
                for bin_name, mask in timestep_bins.items():
                    if not mask.any():
                        continue
                    for idx, name in enumerate(self.expert_names):
                        self.latest_stats[f"dsde_{bin_name}_{name}_selected"] = (
                            selected[mask] == idx
                        ).float().mean().detach()
                        self.latest_stats[f"dsde_{bin_name}_{name}_prob"] = (
                            probs[mask, idx].mean().detach()
                        )

    def forward(
        self,
        x,
        residual=None,
        c=None,
        text=None,
        t=None,
        inference_params=None,
        skip=None,
    ):
        if c is None:
            raise RuntimeError("RoutedStateMambaBlock requires timestep condition c")
        probs, selected, router_weights = self._router_outputs(x, c)
        warmup_active = self.training and int(self.routing_updates.item()) < self.warmup_steps
        aux_loss = self._balance_loss(probs)
        if warmup_active or not self.sparse_execute:
            mixed_x = None
            mixed_residual = None
            weights = probs if warmup_active else router_weights
            for idx, name in enumerate(self.expert_names):
                expert_x, expert_residual = self._run_expert(
                    name,
                    x,
                    residual,
                    c,
                    text,
                    inference_params,
                    skip,
                )
                weight = weights[:, idx].to(dtype=expert_x.dtype).view(-1, 1, 1)
                weighted_x = expert_x * weight
                weighted_residual = expert_residual * weight
                mixed_x = weighted_x if mixed_x is None else mixed_x + weighted_x
                mixed_residual = (
                    weighted_residual
                    if mixed_residual is None
                    else mixed_residual + weighted_residual
                )
            output_x, output_residual = mixed_x, mixed_residual
        else:
            output_x = x.new_empty(x.shape)
            output_residual = None
            for idx, name in enumerate(self.expert_names):
                mask = selected == idx
                if mask.any():
                    selected_text = text[mask] if text is not None else None
                    selected_skip = skip[mask] if skip is not None else None
                    selected_residual = residual[mask] if residual is not None else None
                    expert_x, expert_residual = self._run_expert(
                        name,
                        x[mask],
                        selected_residual,
                        c[mask],
                        selected_text,
                        inference_params,
                        selected_skip,
                    )
                    weight = router_weights[mask, idx].to(dtype=expert_x.dtype).view(
                        -1, 1, 1
                    )
                    if output_residual is None:
                        output_residual = expert_residual.new_empty(x.shape)
                    output_x[mask] = expert_x * weight
                    output_residual[mask] = expert_residual
                else:
                    zero_touch = x.sum() * 0.0
                    for param in self.experts[name].parameters():
                        zero_touch = zero_touch + param.sum() * 0.0
                    output_x = output_x + zero_touch
            if output_residual is None:
                output_residual = x.new_empty(x.shape)
        if self.training:
            with torch.no_grad():
                self.routing_updates.add_(1)
        self.latest_aux_loss = aux_loss
        self._update_stats(probs, selected, warmup_active, aux_loss, t=t)
        return output_x, output_residual

def _wrap_dsde_tail_blocks(
    blocks,
    *,
    enabled,
    num_blocks,
    dim,
    condition_dim,
    resolution,
    gamma,
    stage_emb_dim,
    warmup_steps,
    balance_loss_weight,
    random_experts,
    sparse_execute,
    device,
    dtype,
):
    if not enabled:
        return
    num_blocks = max(0, int(num_blocks))
    if num_blocks == 0:
        return
    if num_blocks > len(blocks):
        raise ValueError(
            f"DSDE requested {num_blocks} blocks at resolution {resolution}, "
            f"but processor depth is only {len(blocks)}"
        )
    start_idx = len(blocks) - num_blocks
    for idx in range(start_idx, len(blocks)):
        blocks[idx] = RoutedStateMambaBlock(
            blocks[idx],
            dim=dim,
            condition_dim=condition_dim,
            resolution=resolution,
            gamma=gamma,
            stage_emb_dim=stage_emb_dim,
            warmup_steps=warmup_steps,
            balance_loss_weight=balance_loss_weight,
            random_experts=random_experts,
            sparse_execute=sparse_execute,
            device=device,
            dtype=dtype,
        )

def _collect_dsde_block_stats(blocks):
    dsde_blocks = [block for block in blocks if isinstance(block, RoutedStateMambaBlock)]
    if not dsde_blocks:
        return {}, None
    stats = {
        "uses_dsde_router": 1.0,
        "dsde_block_count": float(len(dsde_blocks)),
    }
    aux_loss = None
    scalar_values = {}
    for block in dsde_blocks:
        if block.latest_aux_loss is not None:
            aux_loss = (
                block.latest_aux_loss
                if aux_loss is None
                else aux_loss + block.latest_aux_loss
            )
        for key, value in block.latest_stats.items():
            if key.startswith("_") or key in {"uses_dsde_router", "dsde_resolution"}:
                continue
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                scalar_values.setdefault(key, []).append(value.detach())
            elif isinstance(value, (int, float)):
                scalar_values.setdefault(key, []).append(
                    torch.tensor(float(value), device=block.stage_embedding.device)
                )
    for key, values in scalar_values.items():
        stats[key] = torch.stack([value.float() for value in values]).mean().detach()
    if aux_loss is not None:
        stats["_dsde_aux_loss_tensor"] = aux_loss
    return stats, aux_loss

class StageDeltaModulationController(nn.Module):
    """DSDE_v2: stage-shared scalar residual modulation of Mamba Delta."""

    def __init__(
        self,
        condition_dim,
        stage_emb_dim,
        hidden_dim,
        resolution,
        gamma=0.1,
        warmup_steps=30000,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.condition_dim = int(condition_dim)
        self.stage_emb_dim = (
            self.condition_dim if stage_emb_dim is None else int(stage_emb_dim)
        )
        self.hidden_dim = int(hidden_dim)
        self.resolution = int(resolution)
        self.gamma = float(gamma)
        self.warmup_steps = int(warmup_steps)
        factory_kwargs = {"device": device, "dtype": dtype}
        self.stage_embedding = nn.Parameter(
            torch.zeros(1, self.stage_emb_dim, **factory_kwargs)
        )
        self.router = nn.Sequential(
            nn.Linear(
                self.condition_dim + self.stage_emb_dim,
                self.hidden_dim,
                **factory_kwargs,
            ),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 1, **factory_kwargs),
        )
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.register_buffer(
            "routing_updates",
            torch.zeros((), dtype=torch.long),
            persistent=False,
        )
        self.latest_stats = {}

    def _warmup_scale(self, dtype, device):
        if not self.training or self.warmup_steps <= 0:
            return torch.ones((), dtype=dtype, device=device)
        progress = self.routing_updates.to(device=device, dtype=dtype) / float(
            self.warmup_steps
        )
        return progress.clamp(0.0, 1.0)

    def forward(self, c, t=None):
        if c is None:
            raise RuntimeError("DSDE_v2 delta modulation requires timestep condition c")
        condition = c.to(dtype=self.stage_embedding.dtype)
        stage_emb = self.stage_embedding.expand(condition.shape[0], -1)
        raw = self.router(torch.cat([condition, stage_emb], dim=-1)).squeeze(-1)
        bounded = torch.tanh(raw)
        warmup_scale = self._warmup_scale(bounded.dtype, bounded.device)
        offset = warmup_scale * self.gamma * bounded
        if self.training:
            with torch.no_grad():
                self.routing_updates.add_(1)
        self._update_stats(raw, bounded, offset, warmup_scale, t=t)
        return offset

    def _update_stats(self, raw, bounded, offset, warmup_scale, t=None):
        stats = {
            "uses_dsde_v2_delta_modulation": 1.0,
            "dsde_v2_resolution": float(self.resolution),
            "dsde_v2_gamma": float(self.gamma),
            "dsde_v2_warmup_steps": float(self.warmup_steps),
            "dsde_v2_warmup_scale": warmup_scale.detach(),
            "dsde_v2_routing_updates": self.routing_updates.detach().float(),
            "dsde_v2_raw_mean": raw.detach().mean(),
            "dsde_v2_raw_std": raw.detach().std(unbiased=False),
            "dsde_v2_offset_mean": offset.detach().mean(),
            "dsde_v2_offset_std": offset.detach().std(unbiased=False),
            "dsde_v2_offset_abs_mean": offset.detach().abs().mean(),
            "dsde_v2_offset_max_abs": offset.detach().abs().max(),
            "dsde_v2_bounded_mean": bounded.detach().mean(),
            "dsde_v2_bounded_abs_mean": bounded.detach().abs().mean(),
        }
        if t is not None:
            tau = t.detach().float().view(-1)
            if tau.numel() == offset.numel():
                if tau.max() > 1.0:
                    tau = tau / tau.max().clamp_min(1.0)
                timestep_bins = {
                    "late": tau <= (1.0 / 3.0),
                    "mid": (tau > (1.0 / 3.0)) & (tau <= (2.0 / 3.0)),
                    "early": tau > (2.0 / 3.0),
                }
                detached_offset = offset.detach()
                for bin_name, mask in timestep_bins.items():
                    if not mask.any():
                        continue
                    bin_offset = detached_offset[mask]
                    stats[f"dsde_v2_{bin_name}_offset_mean"] = bin_offset.mean()
                    stats[f"dsde_v2_{bin_name}_offset_abs_mean"] = (
                        bin_offset.abs().mean()
                    )
        self.latest_stats = stats

def _dsde_v2_stats(controller):
    if controller is None:
        return {}
    return dict(controller.latest_stats)

class StageSSMDynamicsRouter(nn.Module):
    """DSDE_v3: route single-pass Mamba internal SSM dynamics."""

    default_expert_names = ("semantic", "base", "detail")

    def __init__(
        self,
        condition_dim,
        stage_emb_dim,
        hidden_dim,
        resolution,
        warmup_steps=30000,
        warmup_mode="balanced",
        balance_loss_weight=0.0,
        delta_residual_gamma=0.03,
        bc_residual_scale=0.05,
        expert_delta_offsets="-0.05,0.0,0.05",
        expert_b_scales="0.95,1.0,1.05",
        expert_c_scales="1.05,1.0,0.95",
        expert_names=None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.condition_dim = int(condition_dim)
        self.stage_emb_dim = (
            self.condition_dim if stage_emb_dim is None else int(stage_emb_dim)
        )
        self.hidden_dim = int(hidden_dim)
        self.resolution = int(resolution)
        self.warmup_steps = int(warmup_steps)
        self.warmup_mode = str(warmup_mode).strip().lower()
        if self.warmup_mode in {"", "none", "off", "disabled"}:
            self.warmup_mode = "none"
        if self.warmup_mode not in {"none", "balanced"}:
            raise ValueError(
                "dsde_v3_warmup_mode must be 'balanced' or 'none', "
                f"got {warmup_mode!r}"
            )
        self.balance_loss_weight = float(balance_loss_weight)
        self.delta_residual_gamma = float(delta_residual_gamma)
        self.bc_residual_scale = float(bc_residual_scale)
        names = (
            parse_csv_spec(expert_names)
            if expert_names is not None
            else list(self.default_expert_names)
        )
        delta_priors = self._parse_float_values(expert_delta_offsets)
        b_priors = self._parse_float_values(expert_b_scales)
        c_priors = self._parse_float_values(expert_c_scales)
        expert_count = len(delta_priors)
        if not (len(b_priors) == len(c_priors) == expert_count):
            raise ValueError(
                "DSDE_v3 expert priors must have equal lengths: "
                f"delta={len(delta_priors)}, B={len(b_priors)}, C={len(c_priors)}"
            )
        if len(names) != expert_count:
            raise ValueError(
                "dsde_v3_expert_names must match prior count: "
                f"names={len(names)}, priors={expert_count}"
            )
        self.expert_names = tuple(names)
        self.num_experts = expert_count
        factory_kwargs = {"device": device, "dtype": dtype}
        self.stage_embedding = nn.Parameter(
            torch.zeros(1, self.stage_emb_dim, **factory_kwargs)
        )
        self.router = nn.Sequential(
            nn.Linear(
                self.condition_dim + self.stage_emb_dim,
                self.hidden_dim,
                **factory_kwargs,
            ),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.num_experts, **factory_kwargs),
        )
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.register_buffer(
            "delta_prior",
            torch.tensor(delta_priors, **factory_kwargs),
            persistent=True,
        )
        self.register_buffer(
            "b_scale_prior",
            torch.tensor(b_priors, **factory_kwargs),
            persistent=True,
        )
        self.register_buffer(
            "c_scale_prior",
            torch.tensor(c_priors, **factory_kwargs),
            persistent=True,
        )
        self.delta_residual = nn.Parameter(torch.zeros(self.num_experts, **factory_kwargs))
        self.b_scale_residual = nn.Parameter(torch.zeros(self.num_experts, **factory_kwargs))
        self.c_scale_residual = nn.Parameter(torch.zeros(self.num_experts, **factory_kwargs))
        self.register_buffer(
            "routing_updates",
            torch.zeros((), dtype=torch.long),
            persistent=False,
        )
        self.latest_stats = {}
        self.latest_aux_loss = None

    @staticmethod
    def _parse_float_values(value):
        values = parse_csv_spec(value)
        if not values:
            raise ValueError("DSDE_v3 expert prior list must not be empty")
        return [float(item) for item in values]

    def _warmup_scale(self, dtype, device):
        if not self.training or self.warmup_steps <= 0:
            return torch.ones((), dtype=dtype, device=device)
        progress = self.routing_updates.to(device=device, dtype=dtype) / float(
            self.warmup_steps
        )
        return progress.clamp(0.0, 1.0)

    def _expert_parameters(self):
        delta = self.delta_prior + self.delta_residual_gamma * torch.tanh(
            self.delta_residual
        )
        b_scale = self.b_scale_prior * (
            1.0 + self.bc_residual_scale * torch.tanh(self.b_scale_residual)
        )
        c_scale = self.c_scale_prior * (
            1.0 + self.bc_residual_scale * torch.tanh(self.c_scale_residual)
        )
        return delta, b_scale, c_scale

    def _selected_indices(self, probs):
        if (
            self.training
            and self.warmup_mode == "balanced"
            and int(self.routing_updates.item()) < self.warmup_steps
        ):
            base = torch.arange(probs.shape[0], device=probs.device)
            return (base + self.routing_updates.to(device=probs.device)) % self.num_experts
        return torch.argmax(probs, dim=-1)

    def _balance_loss(self, probs):
        if self.balance_loss_weight <= 0.0:
            return probs.new_tensor(0.0)
        target = probs.new_full((self.num_experts,), 1.0 / float(self.num_experts))
        return self.balance_loss_weight * (probs.mean(dim=0) - target).pow(2).mean()

    def forward(self, c, t=None, external_logits=None, external_stats=None):
        if c is None:
            raise RuntimeError("DSDE_v3 dynamics routing requires timestep condition c")
        condition = c.to(dtype=self.stage_embedding.dtype)
        if external_logits is None:
            stage_emb = self.stage_embedding.expand(condition.shape[0], -1)
            logits = self.router(torch.cat([condition, stage_emb], dim=-1))
        else:
            if (
                external_logits.dim() != 2
                or external_logits.shape[0] != condition.shape[0]
                or external_logits.shape[-1] != self.num_experts
            ):
                raise ValueError(
                    "DSDE_v3 external_logits must have shape "
                    f"[batch, {self.num_experts}], got {tuple(external_logits.shape)}"
                )
            logits = external_logits.to(dtype=condition.dtype)
        probs = torch.softmax(logits, dim=-1)
        selected = self._selected_indices(probs)
        selected_mask = F.one_hot(selected, num_classes=self.num_experts).to(
            dtype=probs.dtype
        )
        router_weights = selected_mask + probs - probs.detach()
        delta_table, b_table, c_table = self._expert_parameters()
        delta = router_weights @ delta_table.to(dtype=router_weights.dtype)
        b_scale = router_weights @ b_table.to(dtype=router_weights.dtype)
        c_scale = router_weights @ c_table.to(dtype=router_weights.dtype)
        warmup_scale = self._warmup_scale(router_weights.dtype, router_weights.device)
        delta = warmup_scale * delta
        b_scale = 1.0 + warmup_scale * (b_scale - 1.0)
        c_scale = 1.0 + warmup_scale * (c_scale - 1.0)
        aux_loss = self._balance_loss(probs)
        if self.training:
            with torch.no_grad():
                self.routing_updates.add_(1)
        self.latest_aux_loss = aux_loss
        self._update_stats(
            logits,
            probs,
            selected,
            delta,
            b_scale,
            c_scale,
            warmup_scale,
            delta_table,
            b_table,
            c_table,
            aux_loss,
            t=t,
            external_stats=external_stats,
        )
        return {
            "delta_bias_offset": delta,
            "b_scale": b_scale,
            "c_scale": c_scale,
        }

    def _update_stats(
        self,
        logits,
        probs,
        selected,
        delta,
        b_scale,
        c_scale,
        warmup_scale,
        delta_table,
        b_table,
        c_table,
        aux_loss,
        t=None,
        external_stats=None,
    ):
        detached_probs = probs.detach()
        stats = {
            "uses_dsde_v3_dynamics_router": 1.0,
            "dsde_v3_resolution": float(self.resolution),
            "dsde_v3_warmup_steps": float(self.warmup_steps),
            "dsde_v3_warmup_scale": warmup_scale.detach(),
            "dsde_v3_routing_updates": self.routing_updates.detach().float(),
            "dsde_v3_entropy": (
                -(detached_probs * detached_probs.clamp_min(1e-8).log())
                .sum(dim=-1)
                .mean()
            ),
            "dsde_v3_logit_std": logits.detach().std(unbiased=False),
            "dsde_v3_aux_loss": aux_loss.detach(),
            "dsde_v3_delta_mean": delta.detach().mean(),
            "dsde_v3_delta_std": delta.detach().std(unbiased=False),
            "dsde_v3_delta_abs_mean": delta.detach().abs().mean(),
            "dsde_v3_b_scale_mean": b_scale.detach().mean(),
            "dsde_v3_b_scale_std": b_scale.detach().std(unbiased=False),
            "dsde_v3_c_scale_mean": c_scale.detach().mean(),
            "dsde_v3_c_scale_std": c_scale.detach().std(unbiased=False),
        }
        if external_stats:
            for key, value in external_stats.items():
                stats[f"integrated_v1_{key}"] = value
        for idx, name in enumerate(self.expert_names):
            stats[f"dsde_v3_{name}_selected"] = (
                selected == idx
            ).float().mean().detach()
            stats[f"dsde_v3_{name}_prob"] = detached_probs[:, idx].mean()
            stats[f"dsde_v3_{name}_delta"] = delta_table[idx].detach()
            stats[f"dsde_v3_{name}_b_scale"] = b_table[idx].detach()
            stats[f"dsde_v3_{name}_c_scale"] = c_table[idx].detach()
        if t is not None:
            tau = t.detach().float().view(-1)
            if tau.numel() == selected.numel():
                if tau.max() > 1.0:
                    tau = tau / tau.max().clamp_min(1.0)
                timestep_bins = {
                    "late": tau <= (1.0 / 3.0),
                    "mid": (tau > (1.0 / 3.0)) & (tau <= (2.0 / 3.0)),
                    "early": tau > (2.0 / 3.0),
                }
                for bin_name, mask in timestep_bins.items():
                    if not mask.any():
                        continue
                    stats[f"dsde_v3_{bin_name}_delta_mean"] = (
                        delta.detach()[mask].mean()
                    )
                    stats[f"dsde_v3_{bin_name}_b_scale_mean"] = (
                        b_scale.detach()[mask].mean()
                    )
                    stats[f"dsde_v3_{bin_name}_c_scale_mean"] = (
                        c_scale.detach()[mask].mean()
                    )
                    for idx, name in enumerate(self.expert_names):
                        stats[f"dsde_v3_{bin_name}_{name}_selected"] = (
                            selected[mask] == idx
                        ).float().mean().detach()
        self.latest_stats = stats

class StageSSMNormalizedDynamicsRouter(nn.Module):
    """DSDE_v4: route normalized SSM dynamics directions with learned scale."""

    default_expert_names = ("slow", "base", "fast")

    def __init__(
        self,
        condition_dim,
        stage_emb_dim,
        hidden_dim,
        resolution,
        warmup_steps=30000,
        warmup_mode="balanced",
        balance_loss_weight=0.0,
        max_delta=0.05,
        max_bc_offset=0.05,
        delta_scale_init=0.7,
        bc_scale_init=1.0,
        time_scale_strength=0.5,
        load_bias_strength=0.0,
        load_bias_ema=0.99,
        expert_directions="-1,0,1",
        expert_names=None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.condition_dim = int(condition_dim)
        self.stage_emb_dim = (
            self.condition_dim if stage_emb_dim is None else int(stage_emb_dim)
        )
        self.hidden_dim = int(hidden_dim)
        self.resolution = int(resolution)
        self.warmup_steps = int(warmup_steps)
        self.warmup_mode = str(warmup_mode).strip().lower()
        if self.warmup_mode in {"", "none", "off", "disabled"}:
            self.warmup_mode = "none"
        if self.warmup_mode not in {"none", "balanced"}:
            raise ValueError(
                "dsde_v4_warmup_mode must be 'balanced' or 'none', "
                f"got {warmup_mode!r}"
            )
        self.balance_loss_weight = float(balance_loss_weight)
        self.max_delta = float(max_delta)
        self.max_bc_offset = float(max_bc_offset)
        self.time_scale_strength = float(time_scale_strength)
        self.load_bias_strength = float(load_bias_strength)
        self.load_bias_ema = float(load_bias_ema)
        directions = self._parse_float_values(expert_directions)
        names = (
            parse_csv_spec(expert_names)
            if expert_names is not None
            else list(self.default_expert_names)
        )
        if len(names) != len(directions):
            raise ValueError(
                "dsde_v4_expert_names must match direction count: "
                f"names={len(names)}, directions={len(directions)}"
            )
        self.expert_names = tuple(names)
        self.num_experts = len(directions)
        factory_kwargs = {"device": device, "dtype": dtype}
        self.stage_embedding = nn.Parameter(
            torch.zeros(1, self.stage_emb_dim, **factory_kwargs)
        )
        input_dim = self.condition_dim + self.stage_emb_dim
        self.router = nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim, **factory_kwargs),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.num_experts, **factory_kwargs),
        )
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.time_scale_router = nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim, **factory_kwargs),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 3, **factory_kwargs),
        )
        nn.init.zeros_(self.time_scale_router[-1].weight)
        nn.init.zeros_(self.time_scale_router[-1].bias)
        self.register_buffer(
            "direction_table",
            torch.tensor(directions, **factory_kwargs),
            persistent=True,
        )
        self.delta_stage_scale_logit = nn.Parameter(
            torch.full(
                (),
                self._init_logit(delta_scale_init),
                **factory_kwargs,
            )
        )
        self.b_stage_scale_logit = nn.Parameter(
            torch.full((), self._init_logit(bc_scale_init), **factory_kwargs)
        )
        self.c_stage_scale_logit = nn.Parameter(
            torch.full((), self._init_logit(bc_scale_init), **factory_kwargs)
        )
        self.register_buffer(
            "usage_ema",
            torch.full(
                (self.num_experts,),
                1.0 / float(self.num_experts),
                **factory_kwargs,
            ),
            persistent=False,
        )
        self.register_buffer(
            "routing_updates",
            torch.zeros((), dtype=torch.long),
            persistent=False,
        )
        self.latest_stats = {}
        self.latest_aux_loss = None

    @staticmethod
    def _parse_float_values(value):
        values = parse_csv_spec(value)
        if not values:
            raise ValueError("DSDE_v4 expert direction list must not be empty")
        return [float(item) for item in values]

    @staticmethod
    def _init_logit(value):
        value = min(max(float(value), 1e-4), 1.0 - 1e-4)
        return math.log(value / (1.0 - value))

    def _warmup_scale(self, dtype, device):
        if not self.training or self.warmup_steps <= 0:
            return torch.ones((), dtype=dtype, device=device)
        progress = self.routing_updates.to(device=device, dtype=dtype) / float(
            self.warmup_steps
        )
        return progress.clamp(0.0, 1.0)

    def _time_scales(self, router_input):
        if self.time_scale_strength <= 0.0:
            ones = router_input.new_ones((router_input.shape[0], 3))
            return ones[:, 0], ones[:, 1], ones[:, 2]
        raw = self.time_scale_router(router_input)
        scales = 1.0 + self.time_scale_strength * torch.tanh(raw)
        return scales[:, 0], scales[:, 1], scales[:, 2]

    def _choice_logits(self, logits):
        if self.load_bias_strength <= 0.0:
            return logits
        target = self.usage_ema.new_full(
            (self.num_experts,), 1.0 / float(self.num_experts)
        )
        load_bias = self.load_bias_strength * (target - self.usage_ema)
        return logits + load_bias.to(dtype=logits.dtype, device=logits.device)

    def _selected_indices(self, probs):
        if (
            self.training
            and self.warmup_mode == "balanced"
            and int(self.routing_updates.item()) < self.warmup_steps
        ):
            base = torch.arange(probs.shape[0], device=probs.device)
            return (base + self.routing_updates.to(device=probs.device)) % self.num_experts
        return torch.argmax(probs, dim=-1)

    def _balance_loss(self, probs):
        if self.balance_loss_weight <= 0.0:
            return probs.new_tensor(0.0)
        target = probs.new_full((self.num_experts,), 1.0 / float(self.num_experts))
        return self.balance_loss_weight * (probs.mean(dim=0) - target).pow(2).mean()

    def forward(self, c, t=None, external_logits=None, external_stats=None):
        if c is None:
            raise RuntimeError("DSDE_v4 dynamics routing requires timestep condition c")
        condition = c.to(dtype=self.stage_embedding.dtype)
        stage_emb = self.stage_embedding.expand(condition.shape[0], -1)
        router_input = torch.cat([condition, stage_emb], dim=-1)
        if external_logits is None:
            logits = self.router(router_input)
        else:
            if (
                external_logits.dim() != 2
                or external_logits.shape[0] != condition.shape[0]
                or external_logits.shape[-1] != self.num_experts
            ):
                raise ValueError(
                    "DSDE_v4 external_logits must have shape "
                    f"[batch, {self.num_experts}], got {tuple(external_logits.shape)}"
                )
            logits = external_logits.to(dtype=condition.dtype)
        probs = torch.softmax(logits, dim=-1)
        choice_probs = torch.softmax(self._choice_logits(logits), dim=-1)
        selected = self._selected_indices(choice_probs)
        selected_mask = F.one_hot(selected, num_classes=self.num_experts).to(
            dtype=probs.dtype
        )
        router_weights = selected_mask + probs - probs.detach()
        direction = router_weights @ self.direction_table.to(dtype=router_weights.dtype)
        delta_time_scale, b_time_scale, c_time_scale = self._time_scales(router_input)
        delta_stage_scale = torch.sigmoid(self.delta_stage_scale_logit).to(
            dtype=router_weights.dtype
        )
        b_stage_scale = torch.sigmoid(self.b_stage_scale_logit).to(
            dtype=router_weights.dtype
        )
        c_stage_scale = torch.sigmoid(self.c_stage_scale_logit).to(
            dtype=router_weights.dtype
        )
        warmup_scale = self._warmup_scale(router_weights.dtype, router_weights.device)
        delta = (
            warmup_scale
            * direction
            * self.max_delta
            * delta_stage_scale
            * delta_time_scale.to(dtype=router_weights.dtype)
        )
        b_offset = (
            warmup_scale
            * direction
            * self.max_bc_offset
            * b_stage_scale
            * b_time_scale.to(dtype=router_weights.dtype)
        )
        c_offset = (
            warmup_scale
            * direction
            * self.max_bc_offset
            * c_stage_scale
            * c_time_scale.to(dtype=router_weights.dtype)
        )
        b_scale = 1.0 + b_offset
        c_scale = 1.0 - c_offset
        aux_loss = self._balance_loss(probs)
        if self.training:
            with torch.no_grad():
                usage = selected_mask.detach().mean(dim=0).to(dtype=self.usage_ema.dtype)
                self.usage_ema.mul_(self.load_bias_ema).add_(
                    usage.to(device=self.usage_ema.device)
                    * (1.0 - self.load_bias_ema)
                )
                self.routing_updates.add_(1)
        self.latest_aux_loss = aux_loss
        self._update_stats(
            logits,
            probs,
            choice_probs,
            selected,
            delta,
            b_scale,
            c_scale,
            warmup_scale,
            delta_stage_scale,
            b_stage_scale,
            c_stage_scale,
            delta_time_scale,
            b_time_scale,
            c_time_scale,
            aux_loss,
            t=t,
            external_stats=external_stats,
        )
        return {
            "delta_bias_offset": delta,
            "b_scale": b_scale,
            "c_scale": c_scale,
        }

    def _update_stats(
        self,
        logits,
        probs,
        choice_probs,
        selected,
        delta,
        b_scale,
        c_scale,
        warmup_scale,
        delta_stage_scale,
        b_stage_scale,
        c_stage_scale,
        delta_time_scale,
        b_time_scale,
        c_time_scale,
        aux_loss,
        t=None,
        external_stats=None,
    ):
        detached_probs = probs.detach()
        detached_choice_probs = choice_probs.detach()
        direction_table = self.direction_table.detach().to(dtype=delta.dtype)
        delta_expert = direction_table * self.max_delta * delta_stage_scale.detach()
        b_expert = 1.0 + direction_table * self.max_bc_offset * b_stage_scale.detach()
        c_expert = 1.0 - direction_table * self.max_bc_offset * c_stage_scale.detach()
        stats = {
            "uses_dsde_v4_dynamics_router": 1.0,
            "dsde_v4_resolution": float(self.resolution),
            "dsde_v4_warmup_steps": float(self.warmup_steps),
            "dsde_v4_warmup_scale": warmup_scale.detach(),
            "dsde_v4_routing_updates": self.routing_updates.detach().float(),
            "dsde_v4_entropy": (
                -(detached_probs * detached_probs.clamp_min(1e-8).log())
                .sum(dim=-1)
                .mean()
            ),
            "dsde_v4_choice_entropy": (
                -(
                    detached_choice_probs
                    * detached_choice_probs.clamp_min(1e-8).log()
                )
                .sum(dim=-1)
                .mean()
            ),
            "dsde_v4_logit_std": logits.detach().std(unbiased=False),
            "dsde_v4_aux_loss": aux_loss.detach(),
            "dsde_v4_delta_mean": delta.detach().mean(),
            "dsde_v4_delta_std": delta.detach().std(unbiased=False),
            "dsde_v4_delta_abs_mean": delta.detach().abs().mean(),
            "dsde_v4_b_scale_mean": b_scale.detach().mean(),
            "dsde_v4_b_scale_std": b_scale.detach().std(unbiased=False),
            "dsde_v4_c_scale_mean": c_scale.detach().mean(),
            "dsde_v4_c_scale_std": c_scale.detach().std(unbiased=False),
            "dsde_v4_delta_stage_scale": delta_stage_scale.detach(),
            "dsde_v4_b_stage_scale": b_stage_scale.detach(),
            "dsde_v4_c_stage_scale": c_stage_scale.detach(),
            "dsde_v4_delta_time_scale_mean": delta_time_scale.detach().mean(),
            "dsde_v4_delta_time_scale_std": delta_time_scale.detach().std(
                unbiased=False
            ),
            "dsde_v4_b_time_scale_mean": b_time_scale.detach().mean(),
            "dsde_v4_c_time_scale_mean": c_time_scale.detach().mean(),
            "dsde_v4_usage_ema_std": self.usage_ema.detach().std(unbiased=False),
        }
        if external_stats:
            for key, value in external_stats.items():
                stats[f"integrated_v1_{key}"] = value
        for idx, name in enumerate(self.expert_names):
            stats[f"dsde_v4_{name}_selected"] = (
                selected == idx
            ).float().mean().detach()
            stats[f"dsde_v4_{name}_prob"] = detached_probs[:, idx].mean()
            stats[f"dsde_v4_{name}_choice_prob"] = detached_choice_probs[:, idx].mean()
            stats[f"dsde_v4_{name}_direction"] = direction_table[idx].detach()
            stats[f"dsde_v4_{name}_delta_nominal"] = delta_expert[idx].detach()
            stats[f"dsde_v4_{name}_b_scale_nominal"] = b_expert[idx].detach()
            stats[f"dsde_v4_{name}_c_scale_nominal"] = c_expert[idx].detach()
            stats[f"dsde_v4_{name}_usage_ema"] = self.usage_ema[idx].detach()
        if t is not None:
            tau = t.detach().float().view(-1)
            if tau.numel() == selected.numel():
                if tau.max() > 1.0:
                    tau = tau / tau.max().clamp_min(1.0)
                timestep_bins = {
                    "late": tau <= (1.0 / 3.0),
                    "mid": (tau > (1.0 / 3.0)) & (tau <= (2.0 / 3.0)),
                    "early": tau > (2.0 / 3.0),
                }
                for bin_name, mask in timestep_bins.items():
                    if not mask.any():
                        continue
                    stats[f"dsde_v4_{bin_name}_delta_mean"] = (
                        delta.detach()[mask].mean()
                    )
                    stats[f"dsde_v4_{bin_name}_b_scale_mean"] = (
                        b_scale.detach()[mask].mean()
                    )
                    stats[f"dsde_v4_{bin_name}_c_scale_mean"] = (
                        c_scale.detach()[mask].mean()
                    )
                    for idx, name in enumerate(self.expert_names):
                        stats[f"dsde_v4_{bin_name}_{name}_selected"] = (
                            selected[mask] == idx
                        ).float().mean().detach()
        self.latest_stats = stats

class StageSSMCenteredDynamicsRouter(nn.Module):
    """DSDE_v5: route local SSM dynamics modes around a learned center."""

    default_expert_names = ("retain", "base", "update")

    def __init__(
        self,
        condition_dim,
        stage_emb_dim,
        hidden_dim,
        resolution,
        warmup_steps=30000,
        warmup_mode="balanced",
        balance_loss_weight=0.0,
        max_delta_center=0.10,
        max_delta_width=0.05,
        max_bc_center=0.05,
        max_bc_width=0.05,
        width_scale_init=0.7,
        time_scale_strength=0.5,
        load_bias_strength=0.0,
        load_bias_ema=0.99,
        expert_anchors="-1,0,1",
        expert_names=None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.condition_dim = int(condition_dim)
        self.stage_emb_dim = (
            self.condition_dim if stage_emb_dim is None else int(stage_emb_dim)
        )
        self.hidden_dim = int(hidden_dim)
        self.resolution = int(resolution)
        self.warmup_steps = int(warmup_steps)
        self.warmup_mode = str(warmup_mode).strip().lower()
        if self.warmup_mode in {"", "none", "off", "disabled"}:
            self.warmup_mode = "none"
        if self.warmup_mode not in {"none", "balanced"}:
            raise ValueError(
                "dsde_v5_warmup_mode must be 'balanced' or 'none', "
                f"got {warmup_mode!r}"
            )
        self.balance_loss_weight = float(balance_loss_weight)
        self.max_delta_center = float(max_delta_center)
        self.max_delta_width = float(max_delta_width)
        self.max_bc_center = float(max_bc_center)
        self.max_bc_width = float(max_bc_width)
        self.time_scale_strength = float(time_scale_strength)
        self.load_bias_strength = float(load_bias_strength)
        self.load_bias_ema = float(load_bias_ema)
        anchors = StageSSMNormalizedDynamicsRouter._parse_float_values(expert_anchors)
        names = (
            parse_csv_spec(expert_names)
            if expert_names is not None
            else list(self.default_expert_names)
        )
        if len(names) != len(anchors):
            raise ValueError(
                "dsde_v5_expert_names must match anchor count: "
                f"names={len(names)}, anchors={len(anchors)}"
            )
        self.expert_names = tuple(names)
        self.num_experts = len(anchors)
        factory_kwargs = {"device": device, "dtype": dtype}
        self.stage_embedding = nn.Parameter(
            torch.zeros(1, self.stage_emb_dim, **factory_kwargs)
        )
        input_dim = self.condition_dim + self.stage_emb_dim
        self.router = nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim, **factory_kwargs),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.num_experts, **factory_kwargs),
        )
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.center_router = nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim, **factory_kwargs),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 3, **factory_kwargs),
        )
        nn.init.zeros_(self.center_router[-1].weight)
        nn.init.zeros_(self.center_router[-1].bias)
        self.width_time_router = nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim, **factory_kwargs),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 3, **factory_kwargs),
        )
        nn.init.zeros_(self.width_time_router[-1].weight)
        nn.init.zeros_(self.width_time_router[-1].bias)
        self.register_buffer(
            "anchor_table",
            torch.tensor(anchors, **factory_kwargs),
            persistent=True,
        )
        width_logit = StageSSMNormalizedDynamicsRouter._init_logit(width_scale_init)
        self.delta_width_stage_logit = nn.Parameter(
            torch.full((), width_logit, **factory_kwargs)
        )
        self.b_width_stage_logit = nn.Parameter(
            torch.full((), width_logit, **factory_kwargs)
        )
        self.c_width_stage_logit = nn.Parameter(
            torch.full((), width_logit, **factory_kwargs)
        )
        self.register_buffer(
            "usage_ema",
            torch.full(
                (self.num_experts,),
                1.0 / float(self.num_experts),
                **factory_kwargs,
            ),
            persistent=False,
        )
        self.register_buffer(
            "routing_updates",
            torch.zeros((), dtype=torch.long),
            persistent=False,
        )
        self.latest_stats = {}
        self.latest_aux_loss = None

    def _warmup_scale(self, dtype, device):
        if not self.training or self.warmup_steps <= 0:
            return torch.ones((), dtype=dtype, device=device)
        progress = self.routing_updates.to(device=device, dtype=dtype) / float(
            self.warmup_steps
        )
        return progress.clamp(0.0, 1.0)

    def _width_time_scales(self, router_input):
        if self.time_scale_strength <= 0.0:
            ones = router_input.new_ones((router_input.shape[0], 3))
            return ones[:, 0], ones[:, 1], ones[:, 2]
        raw = self.width_time_router(router_input)
        scales = 1.0 + self.time_scale_strength * torch.tanh(raw)
        return scales[:, 0], scales[:, 1], scales[:, 2]

    def _choice_logits(self, logits):
        if self.load_bias_strength <= 0.0:
            return logits
        target = self.usage_ema.new_full(
            (self.num_experts,), 1.0 / float(self.num_experts)
        )
        load_bias = self.load_bias_strength * (target - self.usage_ema)
        return logits + load_bias.to(dtype=logits.dtype, device=logits.device)

    def _selected_indices(self, probs):
        if (
            self.training
            and self.warmup_mode == "balanced"
            and int(self.routing_updates.item()) < self.warmup_steps
        ):
            base = torch.arange(probs.shape[0], device=probs.device)
            return (base + self.routing_updates.to(device=probs.device)) % self.num_experts
        return torch.argmax(probs, dim=-1)

    def _balance_loss(self, probs):
        if self.balance_loss_weight <= 0.0:
            return probs.new_tensor(0.0)
        target = probs.new_full((self.num_experts,), 1.0 / float(self.num_experts))
        return self.balance_loss_weight * (probs.mean(dim=0) - target).pow(2).mean()

    def forward(self, c, t=None, external_logits=None, external_stats=None):
        if c is None:
            raise RuntimeError("DSDE_v5 dynamics routing requires timestep condition c")
        condition = c.to(dtype=self.stage_embedding.dtype)
        stage_emb = self.stage_embedding.expand(condition.shape[0], -1)
        router_input = torch.cat([condition, stage_emb], dim=-1)
        if external_logits is None:
            logits = self.router(router_input)
        else:
            if (
                external_logits.dim() != 2
                or external_logits.shape[0] != condition.shape[0]
                or external_logits.shape[-1] != self.num_experts
            ):
                raise ValueError(
                    "DSDE_v5 external_logits must have shape "
                    f"[batch, {self.num_experts}], got {tuple(external_logits.shape)}"
                )
            logits = external_logits.to(dtype=condition.dtype)
        probs = torch.softmax(logits, dim=-1)
        choice_probs = torch.softmax(self._choice_logits(logits), dim=-1)
        selected = self._selected_indices(choice_probs)
        selected_mask = F.one_hot(selected, num_classes=self.num_experts).to(
            dtype=probs.dtype
        )
        router_weights = selected_mask + probs - probs.detach()
        anchor = router_weights @ self.anchor_table.to(dtype=router_weights.dtype)
        warmup_scale = self._warmup_scale(router_weights.dtype, router_weights.device)

        center_raw = self.center_router(router_input)
        delta_center = self.max_delta_center * torch.tanh(center_raw[:, 0])
        b_center = self.max_bc_center * torch.tanh(center_raw[:, 1])
        c_center = self.max_bc_center * torch.tanh(center_raw[:, 2])
        delta_time_scale, b_time_scale, c_time_scale = self._width_time_scales(
            router_input
        )
        delta_width_stage = torch.sigmoid(self.delta_width_stage_logit).to(
            dtype=router_weights.dtype
        )
        b_width_stage = torch.sigmoid(self.b_width_stage_logit).to(
            dtype=router_weights.dtype
        )
        c_width_stage = torch.sigmoid(self.c_width_stage_logit).to(
            dtype=router_weights.dtype
        )
        delta_width = (
            self.max_delta_width
            * delta_width_stage
            * delta_time_scale.to(dtype=router_weights.dtype)
        )
        b_width = (
            self.max_bc_width
            * b_width_stage
            * b_time_scale.to(dtype=router_weights.dtype)
        )
        c_width = (
            self.max_bc_width
            * c_width_stage
            * c_time_scale.to(dtype=router_weights.dtype)
        )
        delta = warmup_scale * (
            delta_center.to(dtype=router_weights.dtype) + anchor * delta_width
        )
        b_offset = warmup_scale * (
            b_center.to(dtype=router_weights.dtype) + anchor * b_width
        )
        c_offset = warmup_scale * (
            c_center.to(dtype=router_weights.dtype) - anchor * c_width
        )
        b_scale = 1.0 + b_offset
        c_scale = 1.0 + c_offset
        aux_loss = self._balance_loss(probs)
        if self.training:
            with torch.no_grad():
                usage = selected_mask.detach().mean(dim=0).to(dtype=self.usage_ema.dtype)
                self.usage_ema.mul_(self.load_bias_ema).add_(
                    usage.to(device=self.usage_ema.device)
                    * (1.0 - self.load_bias_ema)
                )
                self.routing_updates.add_(1)
        self.latest_aux_loss = aux_loss
        self._update_stats(
            logits,
            probs,
            choice_probs,
            selected,
            delta,
            b_scale,
            c_scale,
            warmup_scale,
            delta_center,
            b_center,
            c_center,
            delta_width,
            b_width,
            c_width,
            delta_width_stage,
            b_width_stage,
            c_width_stage,
            aux_loss,
            t=t,
            external_stats=external_stats,
        )
        return {
            "delta_bias_offset": delta,
            "b_scale": b_scale,
            "c_scale": c_scale,
        }

    def _update_stats(
        self,
        logits,
        probs,
        choice_probs,
        selected,
        delta,
        b_scale,
        c_scale,
        warmup_scale,
        delta_center,
        b_center,
        c_center,
        delta_width,
        b_width,
        c_width,
        delta_width_stage,
        b_width_stage,
        c_width_stage,
        aux_loss,
        t=None,
        external_stats=None,
    ):
        detached_probs = probs.detach()
        detached_choice_probs = choice_probs.detach()
        anchor_table = self.anchor_table.detach().to(dtype=delta.dtype)
        center_delta_mean = delta_center.detach().mean()
        center_b_mean = b_center.detach().mean()
        center_c_mean = c_center.detach().mean()
        width_delta_mean = delta_width.detach().mean()
        width_b_mean = b_width.detach().mean()
        width_c_mean = c_width.detach().mean()
        stats = {
            "uses_dsde_v5_dynamics_router": 1.0,
            "dsde_v5_resolution": float(self.resolution),
            "dsde_v5_warmup_steps": float(self.warmup_steps),
            "dsde_v5_warmup_scale": warmup_scale.detach(),
            "dsde_v5_routing_updates": self.routing_updates.detach().float(),
            "dsde_v5_entropy": (
                -(detached_probs * detached_probs.clamp_min(1e-8).log())
                .sum(dim=-1)
                .mean()
            ),
            "dsde_v5_choice_entropy": (
                -(
                    detached_choice_probs
                    * detached_choice_probs.clamp_min(1e-8).log()
                )
                .sum(dim=-1)
                .mean()
            ),
            "dsde_v5_logit_std": logits.detach().std(unbiased=False),
            "dsde_v5_aux_loss": aux_loss.detach(),
            "dsde_v5_delta_mean": delta.detach().mean(),
            "dsde_v5_delta_std": delta.detach().std(unbiased=False),
            "dsde_v5_delta_abs_mean": delta.detach().abs().mean(),
            "dsde_v5_b_scale_mean": b_scale.detach().mean(),
            "dsde_v5_b_scale_std": b_scale.detach().std(unbiased=False),
            "dsde_v5_c_scale_mean": c_scale.detach().mean(),
            "dsde_v5_c_scale_std": c_scale.detach().std(unbiased=False),
            "dsde_v5_delta_center_mean": center_delta_mean,
            "dsde_v5_delta_center_std": delta_center.detach().std(unbiased=False),
            "dsde_v5_b_center_mean": center_b_mean,
            "dsde_v5_c_center_mean": center_c_mean,
            "dsde_v5_delta_width_mean": width_delta_mean,
            "dsde_v5_b_width_mean": width_b_mean,
            "dsde_v5_c_width_mean": width_c_mean,
            "dsde_v5_delta_width_stage_scale": delta_width_stage.detach(),
            "dsde_v5_b_width_stage_scale": b_width_stage.detach(),
            "dsde_v5_c_width_stage_scale": c_width_stage.detach(),
            "dsde_v5_usage_ema_std": self.usage_ema.detach().std(unbiased=False),
        }
        if external_stats:
            for key, value in external_stats.items():
                stats[f"integrated_v1_{key}"] = value
        for idx, name in enumerate(self.expert_names):
            anchor = anchor_table[idx].detach()
            stats[f"dsde_v5_{name}_selected"] = (
                selected == idx
            ).float().mean().detach()
            stats[f"dsde_v5_{name}_prob"] = detached_probs[:, idx].mean()
            stats[f"dsde_v5_{name}_choice_prob"] = detached_choice_probs[:, idx].mean()
            stats[f"dsde_v5_{name}_anchor"] = anchor
            stats[f"dsde_v5_{name}_delta_nominal"] = (
                center_delta_mean + anchor * width_delta_mean
            ).detach()
            stats[f"dsde_v5_{name}_b_scale_nominal"] = (
                1.0 + center_b_mean + anchor * width_b_mean
            ).detach()
            stats[f"dsde_v5_{name}_c_scale_nominal"] = (
                1.0 + center_c_mean - anchor * width_c_mean
            ).detach()
            stats[f"dsde_v5_{name}_usage_ema"] = self.usage_ema[idx].detach()
        if t is not None:
            tau = t.detach().float().view(-1)
            if tau.numel() == selected.numel():
                if tau.max() > 1.0:
                    tau = tau / tau.max().clamp_min(1.0)
                timestep_bins = {
                    "late": tau <= (1.0 / 3.0),
                    "mid": (tau > (1.0 / 3.0)) & (tau <= (2.0 / 3.0)),
                    "early": tau > (2.0 / 3.0),
                }
                for bin_name, mask in timestep_bins.items():
                    if not mask.any():
                        continue
                    stats[f"dsde_v5_{bin_name}_delta_mean"] = (
                        delta.detach()[mask].mean()
                    )
                    stats[f"dsde_v5_{bin_name}_b_scale_mean"] = (
                        b_scale.detach()[mask].mean()
                    )
                    stats[f"dsde_v5_{bin_name}_c_scale_mean"] = (
                        c_scale.detach()[mask].mean()
                    )
                    stats[f"dsde_v5_{bin_name}_delta_center_mean"] = (
                        delta_center.detach()[mask].mean()
                    )
                    for idx, name in enumerate(self.expert_names):
                        stats[f"dsde_v5_{bin_name}_{name}_selected"] = (
                            selected[mask] == idx
                        ).float().mean().detach()
        self.latest_stats = stats

class IntegratedScanContextRoutingV1Controller(nn.Module):
    """Shared timestep-stage policy for DSDE_v3 scan dynamics and context scores."""

    def __init__(
        self,
        stage_resolutions,
        condition_dim,
        scan_expert_count,
        context_expert_count,
        hidden_dim=None,
        stage_emb_dim=None,
        context_mode="replace",
        context_bias_scale=1.0,
        context_warmup_steps=0,
        stage_role_prior_strength=0.0,
        alignment_loss_weight=0.0,
        alignment_warmup_steps=0,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.stage_resolutions = tuple(int(resolution) for resolution in stage_resolutions)
        self.condition_dim = int(condition_dim)
        self.scan_expert_count = int(scan_expert_count)
        self.context_expert_count = int(context_expert_count)
        self.stage_emb_dim = (
            self.condition_dim if stage_emb_dim is None else int(stage_emb_dim)
        )
        self.hidden_dim = self.condition_dim if hidden_dim is None else int(hidden_dim)
        self.context_mode = str(context_mode).strip().lower()
        if self.context_mode in {"", "none", "off"}:
            self.context_mode = "replace"
        if self.context_mode not in {"replace", "residual_bias", "bias"}:
            raise ValueError(
                "integrated scan-context context mode must be 'replace' or "
                f"'residual_bias', got {context_mode!r}"
            )
        if self.context_mode == "bias":
            self.context_mode = "residual_bias"
        self.context_bias_scale = float(context_bias_scale)
        self.context_warmup_steps = int(context_warmup_steps)
        self.stage_role_prior_strength = float(stage_role_prior_strength)
        self.alignment_loss_weight = float(alignment_loss_weight)
        self.alignment_warmup_steps = int(alignment_warmup_steps)
        factory_kwargs = {"device": device, "dtype": dtype}
        self.stage_embeddings = nn.ParameterDict(
            {
                str(resolution): nn.Parameter(
                    torch.zeros(1, self.stage_emb_dim, **factory_kwargs)
                )
                for resolution in self.stage_resolutions
            }
        )
        self.context_embedding = nn.Parameter(
            torch.zeros(1, self.stage_emb_dim, **factory_kwargs)
        )
        self.trunk = nn.Sequential(
            nn.Linear(
                self.condition_dim + self.stage_emb_dim,
                self.hidden_dim,
                **factory_kwargs,
            ),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim, **factory_kwargs),
            nn.SiLU(),
        )
        self.scan_head = nn.Linear(
            self.hidden_dim,
            self.scan_expert_count,
            **factory_kwargs,
        )
        self.context_head = nn.Linear(
            self.hidden_dim,
            self.context_expert_count,
            **factory_kwargs,
        )
        nn.init.zeros_(self.scan_head.weight)
        nn.init.zeros_(self.scan_head.bias)
        nn.init.zeros_(self.context_head.weight)
        nn.init.zeros_(self.context_head.bias)
        self.latest_scan_stats = {}
        self.latest_context_stats = {}
        self.latest_aux_loss = None
        self.latest_alignment_loss = None
        self._latest_scan_probs = {}
        self.register_buffer(
            "policy_updates",
            torch.zeros((), dtype=torch.long),
            persistent=False,
        )

    def _warmup_scale(self, steps, dtype, device):
        if not self.training or int(steps) <= 0:
            return torch.ones((), dtype=dtype, device=device)
        progress = self.policy_updates.to(device=device, dtype=dtype) / float(steps)
        return progress.clamp(0.0, 1.0)

    def _hidden(self, c, embedding):
        condition = c.to(dtype=embedding.dtype)
        stage_emb = embedding.expand(condition.shape[0], -1)
        return self.trunk(torch.cat([condition, stage_emb], dim=-1))

    def _scan_stage_prior(self, resolution, dtype, device):
        prior = torch.zeros(self.scan_expert_count, dtype=dtype, device=device)
        if self.stage_role_prior_strength == 0.0 or self.scan_expert_count <= 0:
            return prior
        if int(resolution) <= min(self.stage_resolutions):
            target = 0
        elif int(resolution) >= max(self.stage_resolutions):
            target = self.scan_expert_count - 1
        else:
            target = min(1, self.scan_expert_count - 1)
        prior[target] = self.stage_role_prior_strength
        prior = prior - prior.mean()
        return prior

    def compute_scan_logits(self, c, resolution):
        resolution = int(resolution)
        key = str(resolution)
        if key not in self.stage_embeddings:
            return None
        logits = self.scan_head(self._hidden(c, self.stage_embeddings[key]))
        prior = self._scan_stage_prior(resolution, logits.dtype, logits.device)
        logits = logits + prior.view(1, -1)
        probs = torch.softmax(logits, dim=-1)
        self._latest_scan_probs[resolution] = probs
        stats = {
            "enabled": logits.new_tensor(1.0).detach(),
            "scan_logits_mean": logits.detach().mean(),
            "scan_logits_std": logits.detach().std(unbiased=False),
            "scan_stage_role_prior_strength": logits.new_tensor(
                self.stage_role_prior_strength
            ).detach(),
            "scan_entropy": (
                -(probs.detach() * probs.detach().clamp_min(1e-8).log())
                .sum(dim=-1)
                .mean()
            ),
        }
        self.latest_scan_stats[resolution] = stats
        return {"logits": logits, "stats": stats}

    def _map_scan_probs_to_context(self, scan_probs):
        context_probs = scan_probs.new_zeros(
            scan_probs.shape[0],
            self.context_expert_count,
        )
        for scan_idx in range(scan_probs.shape[-1]):
            if self.context_expert_count <= 1:
                context_idx = 0
            elif scan_idx == 0:
                context_idx = 0
            elif scan_idx == scan_probs.shape[-1] - 1:
                context_idx = self.context_expert_count - 1
            else:
                context_idx = min(1, self.context_expert_count - 1)
            context_probs[:, context_idx] = (
                context_probs[:, context_idx] + scan_probs[:, scan_idx]
            )
        return context_probs

    def _alignment_loss(self, context_probs):
        if self.alignment_loss_weight <= 0.0 or not self._latest_scan_probs:
            return context_probs.new_tensor(0.0), context_probs.new_tensor(0.0)
        mapped = [
            self._map_scan_probs_to_context(scan_probs.to(dtype=context_probs.dtype))
            for scan_probs in self._latest_scan_probs.values()
            if scan_probs.shape[0] == context_probs.shape[0]
        ]
        if not mapped:
            return context_probs.new_tensor(0.0), context_probs.new_tensor(0.0)
        target = torch.stack(mapped, dim=0).mean(dim=0)
        raw_loss = F.mse_loss(context_probs, target)
        warmup = self._warmup_scale(
            self.alignment_warmup_steps,
            context_probs.dtype,
            context_probs.device,
        )
        return raw_loss, raw_loss * self.alignment_loss_weight * warmup

    def compute_context_logits(self, c, base_logits=None):
        controller_logits = self.context_head(self._hidden(c, self.context_embedding))
        context_warmup = self._warmup_scale(
            self.context_warmup_steps,
            controller_logits.dtype,
            controller_logits.device,
        )
        if base_logits is not None and self.context_mode == "residual_bias":
            logits = base_logits.to(dtype=controller_logits.dtype) + (
                context_warmup * self.context_bias_scale * controller_logits
            )
        else:
            logits = controller_logits
        probs = torch.softmax(logits, dim=-1)
        raw_alignment_loss, aux_loss = self._alignment_loss(probs)
        self.latest_alignment_loss = raw_alignment_loss
        self.latest_aux_loss = aux_loss
        stats = {
            "enabled": logits.new_tensor(1.0).detach(),
            "context_mode_residual_bias": logits.new_tensor(
                float(self.context_mode == "residual_bias")
            ).detach(),
            "context_warmup_scale": context_warmup.detach(),
            "context_bias_scale": logits.new_tensor(self.context_bias_scale).detach(),
            "context_logits_mean": logits.detach().mean(),
            "context_logits_std": logits.detach().std(unbiased=False),
            "context_entropy": (
                -(probs.detach() * probs.detach().clamp_min(1e-8).log())
                .sum(dim=-1)
                .mean()
            ),
            "alignment_loss_raw": raw_alignment_loss.detach(),
            "alignment_loss_effective": aux_loss.detach(),
            "alignment_loss_weight": logits.new_tensor(
                self.alignment_loss_weight
            ).detach(),
            "alignment_warmup_scale": self._warmup_scale(
                self.alignment_warmup_steps,
                logits.dtype,
                logits.device,
            ).detach(),
        }
        self.latest_context_stats = stats
        if self.training:
            with torch.no_grad():
                self.policy_updates.add_(1)
        return {"logits": logits, "stats": stats, "aux_loss": aux_loss}

def _dsde_v3_stats(controller):
    if controller is None:
        return {}
    stats = dict(controller.latest_stats)
    if controller.latest_aux_loss is not None:
        stats["_dsde_v3_aux_loss_tensor"] = controller.latest_aux_loss
    return stats

def _dsde_v4_stats(controller):
    if controller is None:
        return {}
    stats = dict(controller.latest_stats)
    if controller.latest_aux_loss is not None:
        stats["_dsde_v4_aux_loss_tensor"] = controller.latest_aux_loss
    return stats

def _dsde_v5_stats(controller):
    if controller is None:
        return {}
    stats = dict(controller.latest_stats)
    if controller.latest_aux_loss is not None:
        stats["_dsde_v5_aux_loss_tensor"] = controller.latest_aux_loss
    return stats

class RoutedEncoderMambaDepthProcessor(nn.Module):
    def __init__(
        self,
        dim,
        resolution,
        base_depth,
        has_text,
        ssm_cfg,
        norm_epsilon,
        rms_norm,
        residual_in_fp32,
        fused_add_norm,
        drop_path_rate,
        scan_type,
        processor_scan_type,
        processor_window_size,
        processor_shift_size,
        router_top_k,
        use_prefix_efficient_depth_router,
        use_jit,
        use_checkpoint,
        device,
        dtype,
    ):
        super().__init__()
        self.use_encoder_depth_batch1_fast_path = False
        self.use_encoder_depth_cuda_graph = False
        self.dim = int(dim)
        self.resolution = int(resolution)
        self.base_depth = int(base_depth)
        self.router_top_k = int(router_top_k)
        if self.router_top_k != 1:
            raise ValueError(
                "encoder_mamba_depth_router_top_k must be 1 for sparse depth routing, "
                f"got {router_top_k}"
            )
        if int(processor_window_size) > 0:
            raise ValueError(
                "shared-prefix encoder_mamba_depth_router currently supports full-map "
                "Mamba stages only; disable local_mamba_stage_resolutions for routed "
                f"encoder resolution {resolution}"
            )
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.use_prefix_efficient_depth_router = bool(
            use_prefix_efficient_depth_router
        )
        self.use_checkpoint = use_checkpoint
        self.processor_scan_type = processor_scan_type if processor_scan_type else scan_type
        self.branch_names = ["shallow", "base", "deep"]
        self.branch_depths = [
            max(1, self.base_depth - 1),
            max(1, self.base_depth),
            max(1, self.base_depth + 1),
        ]
        self.base_branch_idx = 1
        self.max_depth = max(self.branch_depths)
        factory_kwargs = {"device": device, "dtype": dtype}
        block_kwargs = {"use_jit": use_jit}
        if self.processor_scan_type != "v2":
            block_kwargs.update(
                build_scan_block_kwargs(
                    scan_type=self.processor_scan_type,
                    patch_side_len=resolution,
                    depth=self.max_depth,
                    device=device,
                    extras=0,
                )
            )
        drop_path_values = torch.linspace(0, drop_path_rate, self.max_depth).tolist()
        self.blocks = nn.ModuleList(
            [
                create_block(
                    dim,
                    has_text=has_text,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=layer_idx,
                    scan_type=self.processor_scan_type,
                    drop_path=drop_path_values[layer_idx],
                    **block_kwargs,
                    **factory_kwargs,
                )
                for layer_idx in range(self.max_depth)
            ]
        )
        self.stage_norm = (nn.LayerNorm if not rms_norm else RMSNorm)(
            dim, eps=norm_epsilon, **factory_kwargs
        )
        self.output_proj = nn.Linear(dim, dim, **factory_kwargs)

    def _run_blocks(self, hidden_states, residual, c, text, blocks):
        for block in blocks:
            if self.use_checkpoint:
                hidden_states, residual = torch.utils.checkpoint.checkpoint(
                    block,
                    hidden_states,
                    residual,
                    c,
                    text,
                    use_reentrant=False,
                )
            elif isinstance(block, RoutedStateMambaBlock):
                hidden_states, residual = block(
                    hidden_states,
                    residual=residual,
                    c=c,
                    text=text,
                    t=t,
                )
            else:
                hidden_states, residual = block(
                    hidden_states,
                    residual=residual,
                    c=c,
                    text=text,
                )
        return hidden_states, residual

    def _finalize_depth_tokens(self, input_tokens, hidden_states, residual):
        if not self.fused_add_norm:
            residual = hidden_states if residual is None else residual + hidden_states
            stage_hidden = self.stage_norm(
                residual.to(dtype=self.stage_norm.weight.dtype)
            )
        else:
            fused_add_norm_fn = (
                rms_norm_fn
                if isinstance(self.stage_norm, RMSNorm)
                else layer_norm_fn
            )
            stage_hidden = fused_add_norm_fn(
                hidden_states,
                self.stage_norm.weight,
                self.stage_norm.bias,
                eps=self.stage_norm.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
            )
        output_tokens = input_tokens + self.output_proj(stage_hidden)
        return output_tokens, stage_hidden

    def _run_depth(self, context_map, c, text, depth):
        input_tokens = map_to_tokens(context_map)
        residual = None
        hidden_states = input_tokens
        hidden_states, residual = self._run_blocks(
            hidden_states,
            residual,
            c,
            text,
            self.blocks[: int(depth)],
        )
        output_tokens, stage_hidden = self._finalize_depth_tokens(
            input_tokens,
            hidden_states,
            residual,
        )
        output_map = tokens_to_map(output_tokens, context_map.shape[1:3])
        return output_map, stage_hidden, output_tokens

    def _run_selected_depths_prefix_efficient(
        self,
        context_map,
        c,
        text,
        selected_indices,
    ):
        input_tokens = map_to_tokens(context_map)
        selected_depths = torch.empty_like(selected_indices)
        active_depths = []
        for branch_idx, depth in enumerate(self.branch_depths):
            mask = selected_indices == branch_idx
            if mask.any():
                selected_depths[mask] = int(depth)
                active_depths.append(int(depth))
        active_depths = sorted(set(active_depths))
        if not active_depths:
            return context_map.new_zeros(context_map.shape)

        output_tokens = input_tokens.new_empty(input_tokens.shape)
        full_indices = torch.arange(
            context_map.shape[0],
            device=context_map.device,
        )
        hidden_states = input_tokens
        residual = None
        current_indices = full_indices
        current_depth = 0

        for depth in active_depths:
            keep = selected_depths[current_indices] >= depth
            current_indices = current_indices[keep]
            hidden_states = hidden_states[keep]
            residual = None if residual is None else residual[keep]
            current_c = c[current_indices]
            current_text = text[current_indices] if text is not None else None
            if depth > current_depth:
                hidden_states, residual = self._run_blocks(
                    hidden_states,
                    residual,
                    current_c,
                    current_text,
                    self.blocks[current_depth:depth],
                )
                current_depth = depth

            finish = selected_depths[current_indices] == depth
            if finish.any():
                finish_indices = current_indices[finish]
                finish_tokens, _ = self._finalize_depth_tokens(
                    input_tokens[finish_indices],
                    hidden_states[finish],
                    None if residual is None else residual[finish],
                )
                output_tokens[finish_indices] = finish_tokens

        return tokens_to_map(output_tokens, context_map.shape[1:3])

    def _forward_selected_depths(
        self,
        context_map,
        c,
        text,
        router_weights,
        probabilities,
        selected_indices,
    ):
        if self.use_prefix_efficient_depth_router:
            branch_output_map = self._run_selected_depths_prefix_efficient(
                context_map,
                c,
                text,
                selected_indices,
            )
            selected_weights = router_weights.gather(
                1,
                selected_indices.view(-1, 1),
            ).to(dtype=branch_output_map.dtype)
            output = branch_output_map * selected_weights.view(-1, 1, 1, 1)
            branch_stats = {}
            for branch_idx, name in enumerate(self.branch_names):
                selected = selected_indices == branch_idx
                if selected.any():
                    output_norm = branch_output_map[selected].norm(dim=-1).mean()
                else:
                    output_norm = context_map.new_tensor(0.0)
                branch_stats[name] = {
                    "weight": router_weights[:, branch_idx].mean().detach(),
                    "probability": probabilities[:, branch_idx].mean().detach(),
                    "selected_fraction": selected.float().mean().detach(),
                    "output_norm": output_norm.detach(),
                    "depth": float(self.branch_depths[branch_idx]),
                }
            return output, branch_stats

        output = context_map.new_zeros(context_map.shape)
        branch_stats = {}
        for branch_idx, name in enumerate(self.branch_names):
            selected = selected_indices == branch_idx
            if selected.any():
                selected_context = context_map[selected]
                selected_c = c[selected]
                selected_text = text[selected] if text is not None else None
                branch_output_map, _, _ = self._run_depth(
                    selected_context,
                    selected_c,
                    selected_text,
                    self.branch_depths[branch_idx],
                )
                branch_weight = router_weights[selected, branch_idx].to(
                    dtype=branch_output_map.dtype
                )
                output[selected] = (
                    branch_output_map
                    * branch_weight.view(
                        -1,
                        1,
                        1,
                        1,
                    )
                ).to(dtype=output.dtype)
                output_norm = branch_output_map.norm(dim=-1).mean()
            else:
                output_norm = context_map.new_tensor(0.0)
            branch_stats[name] = {
                "weight": router_weights[:, branch_idx].mean().detach(),
                "probability": probabilities[:, branch_idx].mean().detach(),
                "selected_fraction": selected.float().mean().detach(),
                "output_norm": output_norm.detach(),
                "depth": float(self.branch_depths[branch_idx]),
            }
        return output, branch_stats

    def forward(
        self,
        context_map,
        c,
        text=None,
        router_logits=None,
        controller_stats=None,
    ):
        if router_logits is None:
            router_logits = context_map.new_full(
                (context_map.shape[0], len(self.branch_names)),
                -2.0,
            )
            router_logits[:, self.base_branch_idx] = 2.0
        if (
            self.use_encoder_depth_batch1_fast_path
            and int(context_map.shape[0]) == 1
            and not torch.is_grad_enabled()
        ):
            selected_idx = int(torch.argmax(router_logits[0]).item())
            # Keep the original straight-through arithmetic even in inference.
            # In FP32, (1 + p) - p can be 0.99999994 rather than exactly 1;
            # dropping it can change later BF16 rounding and routing decisions.
            probabilities = torch.softmax(router_logits, dim=-1)
            probability = probabilities[:, selected_idx]
            branch_weight = (1.0 + probability) - probability.detach()
            graph_runner = getattr(self, "_moh_encoder_depth_cuda_graphs", None)
            if self.use_encoder_depth_cuda_graph and graph_runner is not None:
                output = graph_runner.replay(
                    selected_idx,
                    context_map,
                    c,
                    text,
                )
                output = (
                    output * branch_weight.to(output.dtype).view(-1, 1, 1, 1)
                ).to(dtype=context_map.dtype)
                stats = {
                    "resolution": int(self.resolution),
                    "uses_encoder_mamba_depth_router": 1.0,
                    "uses_encoder_depth_batch1_fast_path": 1.0,
                    "uses_encoder_depth_cuda_graph": 1.0,
                    "selected_depth": int(self.branch_depths[selected_idx]),
                }
                if controller_stats:
                    stats.update(controller_stats)
                return output, stats
            # Preserve the exact tensor layout of the generic sparse path while
            # avoiding its three-branch loop and all diagnostic reductions.
            selected = torch.ones(1, dtype=torch.bool, device=context_map.device)
            branch_output, _, _ = self._run_depth(
                context_map[selected],
                c[selected],
                text[selected] if text is not None else None,
                self.branch_depths[selected_idx],
            )
            output = context_map.new_zeros(context_map.shape)
            output[selected] = (
                branch_output
                * branch_weight.to(branch_output.dtype).view(-1, 1, 1, 1)
            ).to(dtype=output.dtype)
            if not bool(getattr(self, "collect_runtime_stats", True)):
                stats = {
                    "resolution": int(self.resolution),
                    "uses_encoder_mamba_depth_router": 1.0,
                    "uses_encoder_depth_batch1_fast_path": 1.0,
                    "selected_depth": int(self.branch_depths[selected_idx]),
                }
                if controller_stats:
                    stats.update(controller_stats)
                return output, stats

        probabilities = torch.softmax(router_logits, dim=-1)
        selected_indices = torch.argmax(router_logits, dim=-1)
        mask = F.one_hot(
            selected_indices,
            num_classes=router_logits.shape[-1],
        ).to(dtype=torch.bool)
        hard_weights = mask.to(dtype=probabilities.dtype)
        router_weights = hard_weights + probabilities - probabilities.detach()
        output, branch_stats = self._forward_selected_depths(
            context_map,
            c,
            text,
            router_weights,
            probabilities,
            selected_indices,
        )
        selected_depth_mean = sum(
            branch_stats[name]["selected_fraction"] * self.branch_depths[idx]
            for idx, name in enumerate(self.branch_names)
        )
        stats = {
            "resolution": int(self.resolution),
            "uses_encoder_mamba_depth_router": 1.0,
            "uses_shared_prefix_depth_router": 1.0,
            "uses_prefix_efficient_depth_router": float(
                self.use_prefix_efficient_depth_router
            ),
            "depth_router_top_k": float(self.router_top_k),
            "base_depth": float(self.base_depth),
            "max_depth": float(self.max_depth),
            "selected_depth_mean": selected_depth_mean.detach(),
            "depth_weights": {
                name: values["weight"] for name, values in branch_stats.items()
            },
            "depth_probabilities": {
                name: values["probability"] for name, values in branch_stats.items()
            },
            "depth_selected_fractions": {
                name: values["selected_fraction"] for name, values in branch_stats.items()
            },
            "depth_output_norms": {
                name: values["output_norm"] for name, values in branch_stats.items()
            },
            "depth_branch_depths": {
                name: values["depth"] for name, values in branch_stats.items()
            },
            "output_norm": output.norm(dim=-1).mean().detach(),
        }
        if controller_stats:
            stats.update(controller_stats)
        return output, stats

class ResolutionOrdinalDepthGate(nn.Module):
    """Resolution-local timestep prior with a bounded channel-statistic residual."""

    def __init__(
        self,
        condition_dim,
        feature_dim,
        hidden_dim,
        channel_residual_scale,
        warmup_steps,
        exploration_prob,
        exploration_decay_steps,
        device,
        dtype,
    ):
        super().__init__()
        hidden_dim = max(8, int(hidden_dim))
        self.channel_residual_scale = float(channel_residual_scale)
        self.warmup_steps = int(warmup_steps)
        self.exploration_prob = float(exploration_prob)
        self.exploration_decay_steps = int(exploration_decay_steps)
        if self.channel_residual_scale < 0.0:
            raise ValueError(
                "encoder_mamba_depth_router_v2_channel_residual_scale must be "
                f"non-negative, got {channel_residual_scale}"
            )
        if self.warmup_steps < 0:
            raise ValueError(
                "encoder_mamba_depth_router_v2_warmup_steps must be non-negative, "
                f"got {warmup_steps}"
            )
        if not 0.0 <= self.exploration_prob <= 1.0:
            raise ValueError(
                "encoder_mamba_depth_router_v2_exploration_prob must be in [0, 1], "
                f"got {exploration_prob}"
            )
        if self.exploration_decay_steps < 0:
            raise ValueError(
                "encoder_mamba_depth_router_v2_exploration_decay_steps must be "
                f"non-negative, got {exploration_decay_steps}"
            )

        self.condition_norm = nn.LayerNorm(
            condition_dim, eps=1e-6, device=device, dtype=dtype
        )
        self.channel_norm = nn.LayerNorm(
            feature_dim * 3, eps=1e-6, device=device, dtype=dtype
        )
        self.time_proj = nn.Linear(
            condition_dim, hidden_dim, device=device, dtype=dtype
        )
        self.time_head = nn.Linear(hidden_dim, 2, device=device, dtype=dtype)
        self.channel_proj = nn.Linear(
            feature_dim * 3, hidden_dim, device=device, dtype=dtype
        )
        self.channel_film = nn.Linear(
            condition_dim, hidden_dim * 2, device=device, dtype=dtype
        )
        self.channel_head = nn.Linear(hidden_dim, 2, device=device, dtype=dtype)
        self.register_buffer(
            "routing_updates",
            torch.zeros((), device=device, dtype=torch.long),
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.time_proj.weight)
        nn.init.zeros_(self.time_proj.bias)
        nn.init.normal_(self.time_head.weight, std=1e-3)
        nn.init.xavier_uniform_(self.channel_proj.weight)
        nn.init.zeros_(self.channel_proj.bias)
        nn.init.zeros_(self.channel_film.weight)
        nn.init.zeros_(self.channel_film.bias)
        nn.init.zeros_(self.channel_head.weight)
        nn.init.zeros_(self.channel_head.bias)
        with torch.no_grad():
            self.time_head.bias.copy_(
                torch.tensor(
                    [2.0, -2.0],
                    device=self.time_head.bias.device,
                    dtype=self.time_head.bias.dtype,
                )
            )

    def _channel_descriptor(self, context_map):
        channel_mean = context_map.mean(dim=(1, 2))
        channel_std = context_map.float().std(
            dim=(1, 2), unbiased=False
        ).to(context_map)
        channel_abs_mean = context_map.abs().mean(dim=(1, 2))
        return self.channel_norm(
            torch.cat([channel_mean, channel_std, channel_abs_mean], dim=-1)
        )

    @staticmethod
    def _ordinal_branch_probabilities(continuation_probabilities):
        continue_base = continuation_probabilities[:, 0]
        continue_deep = continuation_probabilities[:, 1]
        return torch.stack(
            [
                1.0 - continue_base,
                continue_base * (1.0 - continue_deep),
                continue_base * continue_deep,
            ],
            dim=-1,
        )

    @staticmethod
    def _balanced_uniform_depths(batch_size, device):
        assignment = torch.arange(batch_size, device=device) % 3
        permutation = torch.randperm(batch_size, device=device)
        return assignment[permutation]

    def _exploration_probability(self):
        if self.exploration_prob <= 0.0:
            return 0.0
        updates_after_warmup = max(
            0, int(self.routing_updates.item()) - self.warmup_steps
        )
        if self.exploration_decay_steps <= 0:
            return self.exploration_prob
        remaining = max(
            0.0,
            1.0
            - float(updates_after_warmup)
            / float(max(1, self.exploration_decay_steps)),
        )
        return self.exploration_prob * remaining

    def forward(self, condition, context_map, t=None, resolution=None, branch_depths=None):
        condition_summary = self.condition_norm(condition)
        time_hidden = F.gelu(self.time_proj(condition_summary))
        time_logits = self.time_head(time_hidden)

        channel_hidden = self.channel_proj(self._channel_descriptor(context_map))
        channel_scale, channel_shift = self.channel_film(condition_summary).chunk(
            2, dim=-1
        )
        channel_hidden = F.gelu(
            channel_hidden * (1.0 + torch.tanh(channel_scale)) + channel_shift
        )
        channel_delta = torch.tanh(self.channel_head(channel_hidden))
        continuation_logits = (
            time_logits + self.channel_residual_scale * channel_delta
        )
        continuation_probabilities = torch.sigmoid(continuation_logits)
        branch_probabilities = self._ordinal_branch_probabilities(
            continuation_probabilities
        )

        continue_base = continuation_probabilities[:, 0] >= 0.5
        continue_deep = continue_base & (continuation_probabilities[:, 1] >= 0.5)
        selected_indices = continue_base.to(torch.long) + continue_deep.to(torch.long)
        warmup_active = self.training and int(self.routing_updates.item()) < self.warmup_steps
        exploration_probability = (
            self._exploration_probability() if self.training and not warmup_active else 0.0
        )
        random_route_mask = torch.zeros_like(selected_indices, dtype=torch.bool)
        if warmup_active:
            selected_indices = self._balanced_uniform_depths(
                selected_indices.shape[0], selected_indices.device
            )
            random_route_mask = torch.ones_like(selected_indices, dtype=torch.bool)
        elif exploration_probability > 0.0:
            random_route_mask = (
                torch.rand(
                    selected_indices.shape,
                    device=selected_indices.device,
                )
                < exploration_probability
            )
            random_depths = torch.randint(
                0,
                3,
                selected_indices.shape,
                device=selected_indices.device,
            )
            selected_indices = torch.where(
                random_route_mask, random_depths, selected_indices
            )

        mask = F.one_hot(selected_indices, num_classes=3).to(torch.bool)
        hard_weights = mask.to(dtype=branch_probabilities.dtype)
        straight_through_weights = (
            hard_weights + branch_probabilities - branch_probabilities.detach()
        )
        router_weights = torch.where(
            random_route_mask.view(-1, 1),
            hard_weights,
            straight_through_weights,
        )
        if self.training:
            with torch.no_grad():
                self.routing_updates.add_(1)

        stats = {
            "ordinal_continue_base_prob": continuation_probabilities[:, 0]
            .mean()
            .detach(),
            "ordinal_continue_deep_prob": continuation_probabilities[:, 1]
            .mean()
            .detach(),
            "ordinal_time_base_logit": time_logits[:, 0].mean().detach(),
            "ordinal_time_deep_logit": time_logits[:, 1].mean().detach(),
            "ordinal_channel_base_delta": channel_delta[:, 0].mean().detach(),
            "ordinal_channel_deep_delta": channel_delta[:, 1].mean().detach(),
            "ordinal_channel_delta_abs_mean": channel_delta.abs().mean().detach(),
            "ordinal_warmup_active": float(warmup_active),
            "ordinal_exploration_probability": float(exploration_probability),
            "ordinal_random_route_fraction": random_route_mask.float().mean().detach(),
            "ordinal_routing_updates": self.routing_updates.detach().float(),
        }
        return router_weights, branch_probabilities, selected_indices, stats

class GuidedResolutionOrdinalDepthGate(ResolutionOrdinalDepthGate):
    """EDR_v3: timestep-resolution guided ordinal gate with anti-saturation."""

    def __init__(
        self,
        resolution,
        min_resolution,
        max_resolution,
        prior_alpha,
        prior_alpha_end,
        prior_decay_steps,
        prior_temperature,
        logit_limit,
        route_loss_weight,
        depth_loss_weight,
        logit_l2_weight,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.resolution = int(resolution)
        self.min_resolution = int(min_resolution)
        self.max_resolution = int(max_resolution)
        self.prior_alpha = float(prior_alpha)
        self.prior_alpha_end = float(prior_alpha_end)
        self.prior_decay_steps = int(prior_decay_steps)
        self.prior_temperature = float(prior_temperature)
        self.logit_limit = float(logit_limit)
        self.route_loss_weight = float(route_loss_weight)
        self.depth_loss_weight = float(depth_loss_weight)
        self.logit_l2_weight = float(logit_l2_weight)
        if self.prior_temperature <= 0.0:
            raise ValueError(
                "encoder_mamba_depth_router_v3_prior_temperature must be positive, "
                f"got {prior_temperature}"
            )
        if self.logit_limit <= 0.0:
            raise ValueError(
                "encoder_mamba_depth_router_v3_logit_limit must be positive, "
                f"got {logit_limit}"
            )

    def _prior_strength(self):
        if self.prior_decay_steps <= 0:
            return self.prior_alpha
        progress = min(
            1.0,
            float(int(self.routing_updates.item()))
            / float(max(1, self.prior_decay_steps)),
        )
        return self.prior_alpha + (self.prior_alpha_end - self.prior_alpha) * progress

    def _resolution_position(self):
        if self.max_resolution <= self.min_resolution:
            return 0.5
        numerator = math.log2(float(self.resolution)) - math.log2(
            float(self.min_resolution)
        )
        denominator = math.log2(float(self.max_resolution)) - math.log2(
            float(self.min_resolution)
        )
        return max(0.0, min(1.0, numerator / denominator))

    def _target_branch_probabilities(self, t, dtype, device):
        if t is None:
            return None
        t = t.to(device=device, dtype=dtype).view(-1).clamp(0.0, 1.0)
        high_res = torch.full_like(t, self._resolution_position())
        low_res = 1.0 - high_res

        # ICPlan uses x_t = t * data + (1 - t) * noise:
        # low t is high-noise/semantic, high t is low-noise/detail.
        detail_score = 0.70 * t + 0.30 * high_res
        semantic_score = 0.70 * (1.0 - t) + 0.30 * low_res
        mid_t = 1.0 - torch.abs(2.0 * t - 1.0)
        mid_res = 1.0 - torch.abs(2.0 * high_res - 1.0)
        base_score = 0.70 * mid_t + 0.30 * mid_res
        scores = torch.stack([detail_score, base_score, semantic_score], dim=-1)
        return torch.softmax(scores / self.prior_temperature, dim=-1)

    @staticmethod
    def _branch_probabilities_to_continuation_logits(branch_probabilities):
        eps = torch.finfo(branch_probabilities.dtype).eps
        continue_base = (
            branch_probabilities[:, 1] + branch_probabilities[:, 2]
        ).clamp(eps, 1.0 - eps)
        continue_deep = (branch_probabilities[:, 2] / continue_base).clamp(
            eps, 1.0 - eps
        )
        return torch.logit(torch.stack([continue_base, continue_deep], dim=-1))

    def _router_auxiliary_loss(
        self,
        branch_probabilities,
        target_probabilities,
        learned_logits,
        branch_depths,
    ):
        loss = branch_probabilities.new_zeros(())
        route_loss = branch_probabilities.new_zeros(())
        depth_loss = branch_probabilities.new_zeros(())
        logit_l2_loss = learned_logits.float().pow(2).mean()
        if target_probabilities is not None:
            probs = branch_probabilities.float().clamp_min(
                torch.finfo(torch.float32).eps
            )
            route_loss = F.kl_div(
                probs.log(),
                target_probabilities.float(),
                reduction="batchmean",
            )
            depth_values = torch.tensor(
                [float(value) for value in branch_depths],
                device=branch_probabilities.device,
                dtype=torch.float32,
            )
            expected_depth = (branch_probabilities.float() * depth_values).sum(dim=-1)
            target_depth = (target_probabilities.float() * depth_values).sum(dim=-1)
            depth_loss = F.mse_loss(expected_depth, target_depth)
        loss = (
            self.route_loss_weight * route_loss
            + self.depth_loss_weight * depth_loss
            + self.logit_l2_weight * logit_l2_loss
        )
        return loss, route_loss, depth_loss, logit_l2_loss

    def forward(self, condition, context_map, t=None, resolution=None, branch_depths=None):
        del resolution
        if branch_depths is None:
            branch_depths = [3.0, 4.0, 5.0]
        condition_summary = self.condition_norm(condition)
        time_hidden = F.gelu(self.time_proj(condition_summary))
        time_logits = self.time_head(time_hidden)

        channel_hidden = self.channel_proj(self._channel_descriptor(context_map))
        channel_scale, channel_shift = self.channel_film(condition_summary).chunk(
            2, dim=-1
        )
        channel_hidden = F.gelu(
            channel_hidden * (1.0 + torch.tanh(channel_scale)) + channel_shift
        )
        channel_delta = torch.tanh(self.channel_head(channel_hidden))
        learned_logits = time_logits + self.channel_residual_scale * channel_delta
        bounded_logits = self.logit_limit * torch.tanh(
            learned_logits / self.logit_limit
        )

        target_probabilities = self._target_branch_probabilities(
            t,
            dtype=bounded_logits.dtype,
            device=bounded_logits.device,
        )
        prior_strength = self._prior_strength()
        if target_probabilities is None:
            prior_logits = torch.zeros_like(bounded_logits)
        else:
            prior_logits = self._branch_probabilities_to_continuation_logits(
                target_probabilities
            ).to(dtype=bounded_logits.dtype)
        continuation_logits = bounded_logits + prior_strength * prior_logits
        continuation_probabilities = torch.sigmoid(continuation_logits)
        branch_probabilities = self._ordinal_branch_probabilities(
            continuation_probabilities
        )

        router_aux_loss, route_loss, depth_loss, logit_l2_loss = (
            self._router_auxiliary_loss(
                branch_probabilities,
                target_probabilities,
                bounded_logits,
                branch_depths,
            )
        )

        continue_base = continuation_probabilities[:, 0] >= 0.5
        continue_deep = continue_base & (continuation_probabilities[:, 1] >= 0.5)
        selected_indices = continue_base.to(torch.long) + continue_deep.to(torch.long)
        warmup_active = self.training and int(self.routing_updates.item()) < self.warmup_steps
        exploration_probability = (
            self._exploration_probability() if self.training and not warmup_active else 0.0
        )
        random_route_mask = torch.zeros_like(selected_indices, dtype=torch.bool)
        if warmup_active:
            selected_indices = self._balanced_uniform_depths(
                selected_indices.shape[0], selected_indices.device
            )
            random_route_mask = torch.ones_like(selected_indices, dtype=torch.bool)
        elif exploration_probability > 0.0:
            random_route_mask = (
                torch.rand(
                    selected_indices.shape,
                    device=selected_indices.device,
                )
                < exploration_probability
            )
            random_depths = torch.randint(
                0,
                3,
                selected_indices.shape,
                device=selected_indices.device,
            )
            selected_indices = torch.where(
                random_route_mask, random_depths, selected_indices
            )

        mask = F.one_hot(selected_indices, num_classes=3).to(torch.bool)
        hard_weights = mask.to(dtype=branch_probabilities.dtype)
        straight_through_weights = (
            hard_weights + branch_probabilities - branch_probabilities.detach()
        )
        router_weights = torch.where(
            random_route_mask.view(-1, 1),
            hard_weights,
            straight_through_weights,
        )
        if self.training:
            with torch.no_grad():
                self.routing_updates.add_(1)

        if target_probabilities is None:
            target_mean = branch_probabilities.detach().mean(dim=0)
        else:
            target_mean = target_probabilities.detach().mean(dim=0)
        stats = {
            "ordinal_continue_base_prob": continuation_probabilities[:, 0]
            .mean()
            .detach(),
            "ordinal_continue_deep_prob": continuation_probabilities[:, 1]
            .mean()
            .detach(),
            "ordinal_time_base_logit": time_logits[:, 0].mean().detach(),
            "ordinal_time_deep_logit": time_logits[:, 1].mean().detach(),
            "ordinal_channel_base_delta": channel_delta[:, 0].mean().detach(),
            "ordinal_channel_deep_delta": channel_delta[:, 1].mean().detach(),
            "ordinal_channel_delta_abs_mean": channel_delta.abs().mean().detach(),
            "ordinal_warmup_active": float(warmup_active),
            "ordinal_exploration_probability": float(exploration_probability),
            "ordinal_random_route_fraction": random_route_mask.float().mean().detach(),
            "ordinal_routing_updates": self.routing_updates.detach().float(),
            "ordinal_v3_enabled": 1.0,
            "ordinal_v3_prior_strength": float(prior_strength),
            "ordinal_v3_target_shallow_prob": target_mean[0],
            "ordinal_v3_target_base_prob": target_mean[1],
            "ordinal_v3_target_deep_prob": target_mean[2],
            "ordinal_v3_route_prior_loss": route_loss.detach(),
            "ordinal_v3_expected_depth_loss": depth_loss.detach(),
            "ordinal_v3_logit_l2_loss": logit_l2_loss.detach(),
            "ordinal_v3_aux_loss": router_aux_loss.detach(),
            "_router_aux_loss_tensor": router_aux_loss,
        }
        return router_weights, branch_probabilities, selected_indices, stats

class OrdinalRoutedEncoderMambaDepthProcessor(RoutedEncoderMambaDepthProcessor):
    """EDR_v2: resolution-local ordinal routing over shared-prefix depths."""

    def __init__(
        self,
        condition_dim,
        router_hidden_dim,
        channel_residual_scale,
        warmup_steps,
        exploration_prob,
        exploration_decay_steps,
        **kwargs,
    ):
        super().__init__(router_top_k=1, **kwargs)
        self.router_v2_gate = ResolutionOrdinalDepthGate(
            condition_dim=condition_dim,
            feature_dim=self.dim,
            hidden_dim=router_hidden_dim,
            channel_residual_scale=channel_residual_scale,
            warmup_steps=warmup_steps,
            exploration_prob=exploration_prob,
            exploration_decay_steps=exploration_decay_steps,
            device=kwargs["device"],
            dtype=kwargs["dtype"],
        )

    def forward(
        self,
        context_map,
        c,
        text=None,
        router_logits=None,
        controller_stats=None,
        t=None,
    ):
        del router_logits, controller_stats
        router_weights, probabilities, selected_indices, ordinal_stats = (
            self.router_v2_gate(
                c,
                context_map,
                t=t,
                resolution=self.resolution,
                branch_depths=self.branch_depths,
            )
        )
        output = context_map.new_zeros(context_map.shape)
        branch_stats = {}
        for branch_idx, name in enumerate(self.branch_names):
            selected = selected_indices == branch_idx
            depth = self.branch_depths[branch_idx]
            if not selected.any():
                branch_stats[name] = {
                    "weight": router_weights[:, branch_idx].mean().detach(),
                    "probability": probabilities[:, branch_idx].mean().detach(),
                    "selected_fraction": selected.float().mean().detach(),
                    "output_norm": context_map.new_tensor(0.0).detach(),
                    "depth": float(depth),
                }
                continue
            selected_text = text[selected] if text is not None else None
            branch_output, _, _ = self._run_depth(
                context_map[selected],
                c[selected],
                selected_text,
                depth,
            )
            branch_weight = router_weights[selected, branch_idx].to(
                dtype=branch_output.dtype
            ).view(-1, 1, 1, 1)
            output[selected] = (branch_output * branch_weight).to(dtype=output.dtype)
            branch_stats[name] = {
                "weight": router_weights[:, branch_idx].mean().detach(),
                "probability": probabilities[:, branch_idx].mean().detach(),
                "selected_fraction": selected.float().mean().detach(),
                "output_norm": branch_output.norm(dim=-1).mean().detach(),
                "depth": float(depth),
            }
        selected_depth_mean = sum(
            branch_stats[name]["selected_fraction"] * self.branch_depths[idx]
            for idx, name in enumerate(self.branch_names)
        )
        stats = {
            "resolution": int(self.resolution),
            "uses_encoder_mamba_depth_router": 1.0,
            "uses_encoder_mamba_depth_router_v2": 1.0,
            "uses_shared_prefix_depth_router": 1.0,
            "uses_prefix_efficient_depth_router": float(
                self.use_prefix_efficient_depth_router
            ),
            "uses_scale_prior": 0.0,
            "base_depth": float(self.base_depth),
            "max_depth": float(self.max_depth),
            "selected_depth_mean": selected_depth_mean.detach(),
            "depth_weights": {
                name: values["weight"] for name, values in branch_stats.items()
            },
            "depth_probabilities": {
                name: values["probability"] for name, values in branch_stats.items()
            },
            "depth_selected_fractions": {
                name: values["selected_fraction"] for name, values in branch_stats.items()
            },
            "depth_output_norms": {
                name: values["output_norm"] for name, values in branch_stats.items()
            },
            "depth_branch_depths": {
                name: values["depth"] for name, values in branch_stats.items()
            },
            "output_norm": output.norm(dim=-1).mean().detach(),
        }
        stats.update(ordinal_stats)
        return output, stats

class GuidedOrdinalRoutedEncoderMambaDepthProcessor(OrdinalRoutedEncoderMambaDepthProcessor):
    """EDR_v3 processor: EDR_v2 execution with a guided ordinal gate."""

    def __init__(
        self,
        router_min_resolution,
        router_max_resolution,
        prior_alpha,
        prior_alpha_end,
        prior_decay_steps,
        prior_temperature,
        logit_limit,
        route_loss_weight,
        depth_loss_weight,
        logit_l2_weight,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.router_v2_gate = GuidedResolutionOrdinalDepthGate(
            condition_dim=self.router_v2_gate.condition_norm.normalized_shape[0],
            feature_dim=self.dim,
            hidden_dim=self.router_v2_gate.time_proj.out_features,
            channel_residual_scale=self.router_v2_gate.channel_residual_scale,
            warmup_steps=self.router_v2_gate.warmup_steps,
            exploration_prob=self.router_v2_gate.exploration_prob,
            exploration_decay_steps=self.router_v2_gate.exploration_decay_steps,
            resolution=self.resolution,
            min_resolution=router_min_resolution,
            max_resolution=router_max_resolution,
            prior_alpha=prior_alpha,
            prior_alpha_end=prior_alpha_end,
            prior_decay_steps=prior_decay_steps,
            prior_temperature=prior_temperature,
            logit_limit=logit_limit,
            route_loss_weight=route_loss_weight,
            depth_loss_weight=depth_loss_weight,
            logit_l2_weight=logit_l2_weight,
            device=kwargs["device"],
            dtype=kwargs["dtype"],
        )

class FullIndependentGuidedOrdinalMambaDepthProcessor(
    GuidedOrdinalRoutedEncoderMambaDepthProcessor
):
    """EDR_v4: guided ordinal gate with fully independent Mamba branch stacks."""

    def __init__(
        self,
        balance_loss_weight=0.001,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.balance_loss_weight = float(balance_loss_weight)
        dim = int(kwargs["dim"])
        has_text = kwargs["has_text"]
        ssm_cfg = kwargs["ssm_cfg"]
        norm_epsilon = kwargs["norm_epsilon"]
        rms_norm = kwargs["rms_norm"]
        residual_in_fp32 = kwargs["residual_in_fp32"]
        fused_add_norm = kwargs["fused_add_norm"]
        drop_path_rate = kwargs["drop_path_rate"]
        scan_type = kwargs["scan_type"]
        processor_scan_type = (
            kwargs["processor_scan_type"] if kwargs["processor_scan_type"] else scan_type
        )
        use_jit = kwargs["use_jit"]
        device = kwargs["device"]
        dtype = kwargs["dtype"]
        factory_kwargs = {"device": device, "dtype": dtype}
        self.blocks = nn.ModuleList()
        self.branch_blocks = nn.ModuleDict()
        for branch_idx, name in enumerate(self.branch_names):
            depth = int(self.branch_depths[branch_idx])
            block_kwargs = {"use_jit": use_jit}
            if processor_scan_type != "v2":
                block_kwargs.update(
                    build_scan_block_kwargs(
                        scan_type=processor_scan_type,
                        patch_side_len=self.resolution,
                        depth=depth,
                        device=device,
                        extras=0,
                    )
                )
            drop_path_values = torch.linspace(0, drop_path_rate, depth).tolist()
            self.branch_blocks[name] = nn.ModuleList(
                [
                    create_block(
                        dim,
                        has_text=has_text,
                        ssm_cfg=ssm_cfg,
                        norm_epsilon=norm_epsilon,
                        rms_norm=rms_norm,
                        residual_in_fp32=residual_in_fp32,
                        fused_add_norm=fused_add_norm,
                        layer_idx=layer_idx,
                        scan_type=processor_scan_type,
                        drop_path=drop_path_values[layer_idx],
                        **block_kwargs,
                        **factory_kwargs,
                    )
                    for layer_idx in range(depth)
                ]
            )

    def _run_independent_branch(self, context_map, c, text, branch_name):
        input_tokens = map_to_tokens(context_map)
        hidden_states, residual = self._run_blocks(
            input_tokens,
            None,
            c,
            text,
            self.branch_blocks[branch_name],
        )
        output_tokens, stage_hidden = self._finalize_depth_tokens(
            input_tokens,
            hidden_states,
            residual,
        )
        output_map = tokens_to_map(output_tokens, context_map.shape[1:3])
        return output_map, stage_hidden, output_tokens

    def _balance_auxiliary_loss(self, probabilities):
        if self.balance_loss_weight <= 0.0:
            return probabilities.new_zeros(())
        usage = probabilities.float().mean(dim=0)
        target = torch.full_like(usage, 1.0 / float(usage.numel()))
        return self.balance_loss_weight * F.mse_loss(usage, target)

    def forward(
        self,
        context_map,
        c,
        text=None,
        router_logits=None,
        controller_stats=None,
        t=None,
    ):
        del router_logits, controller_stats
        router_weights, probabilities, selected_indices, ordinal_stats = (
            self.router_v2_gate(
                c,
                context_map,
                t=t,
                resolution=self.resolution,
                branch_depths=self.branch_depths,
            )
        )
        output = context_map.new_zeros(context_map.shape)
        branch_stats = {}
        for branch_idx, name in enumerate(self.branch_names):
            selected = selected_indices == branch_idx
            depth = self.branch_depths[branch_idx]
            if not selected.any():
                branch_stats[name] = {
                    "weight": router_weights[:, branch_idx].mean().detach(),
                    "probability": probabilities[:, branch_idx].mean().detach(),
                    "selected_fraction": selected.float().mean().detach(),
                    "output_norm": context_map.new_tensor(0.0).detach(),
                    "depth": float(depth),
                }
                continue
            selected_text = text[selected] if text is not None else None
            branch_output, _, _ = self._run_independent_branch(
                context_map[selected],
                c[selected],
                selected_text,
                name,
            )
            branch_weight = router_weights[selected, branch_idx].to(
                dtype=branch_output.dtype
            ).view(-1, 1, 1, 1)
            output[selected] = (branch_output * branch_weight).to(dtype=output.dtype)
            branch_stats[name] = {
                "weight": router_weights[:, branch_idx].mean().detach(),
                "probability": probabilities[:, branch_idx].mean().detach(),
                "selected_fraction": selected.float().mean().detach(),
                "output_norm": branch_output.norm(dim=-1).mean().detach(),
                "depth": float(depth),
            }

        balance_loss = self._balance_auxiliary_loss(probabilities)
        if balance_loss.requires_grad or self.balance_loss_weight > 0.0:
            aux_loss = ordinal_stats.get("_router_aux_loss_tensor")
            ordinal_stats["_router_aux_loss_tensor"] = (
                balance_loss if aux_loss is None else aux_loss + balance_loss
            )
        selected_depth_mean = sum(
            branch_stats[name]["selected_fraction"] * self.branch_depths[idx]
            for idx, name in enumerate(self.branch_names)
        )
        stats = {
            "resolution": int(self.resolution),
            "uses_encoder_mamba_depth_router": 1.0,
            "uses_encoder_mamba_depth_router_v2": 1.0,
            "uses_encoder_mamba_depth_router_v3": 1.0,
            "uses_encoder_mamba_depth_router_v4": 1.0,
            "uses_full_independent_depth_router": 1.0,
            "uses_shared_prefix_depth_router": 0.0,
            "uses_scale_prior": 0.0,
            "base_depth": float(self.base_depth),
            "max_depth": float(self.max_depth),
            "balance_loss_weight": float(self.balance_loss_weight),
            "balance_loss": balance_loss.detach(),
            "selected_depth_mean": selected_depth_mean.detach(),
            "depth_weights": {
                name: values["weight"] for name, values in branch_stats.items()
            },
            "depth_probabilities": {
                name: values["probability"] for name, values in branch_stats.items()
            },
            "depth_selected_fractions": {
                name: values["selected_fraction"] for name, values in branch_stats.items()
            },
            "depth_output_norms": {
                name: values["output_norm"] for name, values in branch_stats.items()
            },
            "depth_branch_depths": {
                name: values["depth"] for name, values in branch_stats.items()
            },
            "output_norm": output.norm(dim=-1).mean().detach(),
        }
        stats.update(ordinal_stats)
        return output, stats

class RoutedCompressionDownsample2d(nn.Module):
    def __init__(
        self,
        dim,
        stride,
        use_premix,
        premix_depth,
        conv_type,
        condition_dim,
        device,
        dtype,
    ):
        super().__init__()
        self.use_fused_groupnorm_gelu = False
        self.use_compression_router_batch1_fast_path = False
        self.stride = int(stride)
        self.base_premix_depth = int(premix_depth)
        self.branch_premix_depths = [
            max(0, self.base_premix_depth - 1),
            self.base_premix_depth,
            self.base_premix_depth + 1,
        ]
        self.router = FactorizedRouterMLP(
            condition_dim,
            dim,
            3,
            device,
            dtype,
        )
        self.premix_branches = nn.ModuleList(
            [
                self._make_premix_branch(
                    dim,
                    use_premix,
                    branch_premix_depth,
                    conv_type,
                    device,
                    dtype,
                )
                for branch_premix_depth in self.branch_premix_depths
            ]
        )
        self.downsample_norm = nn.GroupNorm(1, dim, eps=1e-6).to(device).to(dtype)
        self.conv = make_spatial_conv2d(
            dim,
            dim,
            kernel_size=3,
            stride=stride,
            padding=1,
            conv_type=conv_type,
            device=device,
            dtype=dtype,
        )
        self.skip = nn.Identity()
        with torch.no_grad():
            # Branch 1 mirrors the non-routed LearnedDownsample2d configuration;
            # the other branches only vary the number of stride-1 premix blocks.
            self.router.output_proj.bias.copy_(
                torch.tensor([-2.0, 2.0, -2.0], device=device, dtype=dtype)
            )

    @staticmethod
    def _make_premix_branch(dim, use_premix, premix_depth, conv_type, device, dtype):
        if not use_premix:
            return nn.Identity()
        if int(premix_depth) == 0:
            return nn.Sequential(
                nn.GroupNorm(1, dim, eps=1e-6).to(device).to(dtype),
                nn.GELU(),
                make_spatial_conv2d(
                    dim,
                    dim,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    conv_type=conv_type,
                    device=device,
                    dtype=dtype,
                ),
            )
        return nn.Sequential(
            *[
                ConvResidualBlock2d(
                    dim,
                    dim,
                    conv_type=conv_type,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(int(premix_depth))
            ]
        )

    def _run_batch1_branch(self, context_map, selected_idx, branch_weight, channel_gate):
        """Run one fixed CMR branch; also used inside inference CUDA graphs."""
        x = context_map.permute(0, 3, 1, 2).contiguous()
        if channel_gate is not None:
            if channel_gate.dim() != 2 or channel_gate.shape[-1] != x.shape[1]:
                raise ValueError(
                    "compression channel_gate must have shape [batch, channels], "
                    f"got {tuple(channel_gate.shape)} for channels={x.shape[1]}"
                )
            x = x * channel_gate.to(dtype=x.dtype).view(1, x.shape[1], 1, 1)
        residual = self.skip(
            F.avg_pool2d(x, kernel_size=self.stride, stride=self.stride)
        )
        branch_input = self.premix_branches[selected_idx](x)
        branch_output = self.conv(
            fused_group_norm_gelu(
                branch_input,
                self.downsample_norm,
                enabled=self.use_fused_groupnorm_gelu,
            )
        )
        if branch_output.shape[-2:] != residual.shape[-2:]:
            residual = F.interpolate(
                residual, size=branch_output.shape[-2:], mode="nearest"
            )
        branch_output = branch_output + residual
        return (
            branch_output
            * branch_weight.to(branch_output.dtype).view(-1, 1, 1, 1)
        ).to(dtype=context_map.dtype).permute(0, 2, 3, 1).contiguous()

    def forward(
        self,
        context_map,
        condition,
        external_logits=None,
        channel_gate=None,
    ):
        logits = self.router(condition, context_map) if external_logits is None else external_logits
        if (
            self.use_compression_router_batch1_fast_path
            and int(context_map.shape[0]) == 1
            and not torch.is_grad_enabled()
        ):
            selected_idx = int(torch.argmax(logits[0]).item())
            probabilities = torch.softmax(logits, dim=-1)
            probability = probabilities[:, selected_idx]
            branch_weight = (1.0 + probability) - probability.detach()
            output_map = self._run_batch1_branch(
                context_map, selected_idx, branch_weight, channel_gate
            )
            if not bool(getattr(self, "collect_runtime_stats", True)):
                return output_map, {
                    "uses_compression_router": 1.0,
                    "uses_compression_batch1_fast_path": 1.0,
                    "output_resolution": int(output_map.shape[1]),
                }
            stats = {
                "uses_compression_router": 1.0,
                "uses_external_compression_logits": float(external_logits is not None),
                "uses_compression_channel_gate": float(channel_gate is not None),
                "uses_compression_batch1_fast_path": 1.0,
                "output_norm": output_map.norm(dim=-1).mean().detach(),
            }
            for branch_idx in range(3):
                stats[f"stride{branch_idx}_weight"] = (
                    branch_weight[0].detach() if branch_idx == selected_idx
                    else probabilities.new_zeros(())
                )
                stats[f"stride{branch_idx}_probability"] = probabilities[
                    0, branch_idx
                ].detach()
                stats[f"stride{branch_idx}_selected"] = output_map.new_tensor(
                    float(branch_idx == selected_idx)
                ).detach()
            return output_map, stats

        probabilities = torch.softmax(logits, dim=-1)
        selected_indices = torch.argmax(logits, dim=-1)
        mask = F.one_hot(selected_indices, num_classes=logits.shape[-1]).to(
            dtype=torch.bool
        )
        if not torch.all(mask.sum(dim=-1) == 1):
            raise RuntimeError("compression router must select exactly one branch")
        hard_weights = mask.to(dtype=probabilities.dtype)
        weights = hard_weights + probabilities - probabilities.detach()

        x = context_map.permute(0, 3, 1, 2).contiguous()
        if channel_gate is not None:
            if channel_gate.dim() != 2 or channel_gate.shape[-1] != x.shape[1]:
                raise ValueError(
                    "compression channel_gate must have shape [batch, channels], "
                    f"got {tuple(channel_gate.shape)} for channels={x.shape[1]}"
                )
            x = x * channel_gate.to(dtype=x.dtype).view(x.shape[0], x.shape[1], 1, 1)
        residual = F.avg_pool2d(x, kernel_size=self.stride, stride=self.stride)
        residual = self.skip(residual)
        output = None
        for branch_idx, premix_branch in enumerate(self.premix_branches):
            selected = selected_indices == branch_idx
            if not selected.any():
                continue
            branch_input = premix_branch(x[selected])
            branch_output = self.conv(
                fused_group_norm_gelu(
                    branch_input,
                    self.downsample_norm,
                    enabled=self.use_fused_groupnorm_gelu,
                )
            )
            branch_residual = residual[selected]
            if branch_output.shape[-2:] != branch_residual.shape[-2:]:
                branch_residual = F.interpolate(
                    branch_residual, size=branch_output.shape[-2:], mode="nearest"
                )
            branch_output = branch_output + branch_residual
            if output is None:
                output = context_map.new_zeros(
                    (context_map.shape[0], *branch_output.shape[1:])
                )
            branch_weight = weights[selected, branch_idx].to(
                dtype=branch_output.dtype
            ).view(-1, 1, 1, 1)
            output[selected] = (branch_output * branch_weight).to(dtype=output.dtype)
        if output is None:
            raise RuntimeError("compression router selected no branches")
        output_map = output.permute(0, 2, 3, 1).contiguous()
        stats = {
            "uses_compression_router": 1.0,
            "uses_external_compression_logits": float(external_logits is not None),
            "uses_compression_channel_gate": float(channel_gate is not None),
            "stride0_weight": weights[:, 0].mean().detach(),
            "stride1_weight": weights[:, 1].mean().detach(),
            "stride2_weight": weights[:, 2].mean().detach(),
            "stride0_probability": probabilities[:, 0].mean().detach(),
            "stride1_probability": probabilities[:, 1].mean().detach(),
            "stride2_probability": probabilities[:, 2].mean().detach(),
            "stride0_selected": mask[:, 0].float().mean().detach(),
            "stride1_selected": mask[:, 1].float().mean().detach(),
            "stride2_selected": mask[:, 2].float().mean().detach(),
            "output_norm": output_map.norm(dim=-1).mean().detach(),
        }
        return output_map, stats

class MapMambaResidualProcessor(nn.Module):
    """Run a stack of Mamba blocks at a fixed spatial resolution."""

    def __init__(
        self,
        dim,
        depth,
        resolution,
        has_text,
        ssm_cfg,
        norm_epsilon,
        rms_norm,
        residual_in_fp32,
        fused_add_norm,
        drop_path_values,
        scan_type,
        use_jit,
        use_checkpoint,
        device,
        dtype,
        use_dsde_router=False,
        dsde_num_blocks=0,
        dsde_gamma=0.5,
        dsde_stage_emb_dim=None,
        dsde_warmup_steps=30000,
        dsde_balance_loss_weight=0.0,
        dsde_random_experts=False,
        dsde_sparse_execute=True,
        use_dsde_v2_delta_modulation=False,
        dsde_v2_gamma=0.1,
        dsde_v2_warmup_steps=30000,
        dsde_v2_stage_emb_dim=None,
        use_dsde_v3_dynamics_router=False,
        dsde_v3_warmup_steps=30000,
        dsde_v3_warmup_mode="balanced",
        dsde_v3_stage_emb_dim=None,
        dsde_v3_balance_loss_weight=0.0,
        dsde_v3_delta_residual_gamma=0.03,
        dsde_v3_bc_residual_scale=0.05,
        dsde_v3_expert_delta_offsets="-0.05,0.0,0.05",
        dsde_v3_expert_b_scales="0.95,1.0,1.05",
        dsde_v3_expert_c_scales="1.05,1.0,0.95",
        dsde_v3_expert_names="semantic,base,detail",
        use_dsde_v4_normalized_dynamics_router=False,
        dsde_v4_warmup_steps=30000,
        dsde_v4_warmup_mode="balanced",
        dsde_v4_stage_emb_dim=None,
        dsde_v4_balance_loss_weight=0.0,
        dsde_v4_max_delta=0.05,
        dsde_v4_max_bc_offset=0.05,
        dsde_v4_delta_scale_init=0.7,
        dsde_v4_bc_scale_init=1.0,
        dsde_v4_time_scale_strength=0.5,
        dsde_v4_load_bias_strength=0.0,
        dsde_v4_load_bias_ema=0.99,
        dsde_v4_expert_directions="-1,0,1",
        dsde_v4_expert_names="slow,base,fast",
        use_dsde_v5_centered_dynamics_router=False,
        dsde_v5_warmup_steps=30000,
        dsde_v5_warmup_mode="balanced",
        dsde_v5_stage_emb_dim=None,
        dsde_v5_balance_loss_weight=0.0,
        dsde_v5_max_delta_center=0.10,
        dsde_v5_max_delta_width=0.05,
        dsde_v5_max_bc_center=0.05,
        dsde_v5_max_bc_width=0.05,
        dsde_v5_width_scale_init=0.7,
        dsde_v5_time_scale_strength=0.5,
        dsde_v5_load_bias_strength=0.0,
        dsde_v5_load_bias_ema=0.99,
        dsde_v5_expert_anchors="-1,0,1",
        dsde_v5_expert_names="retain,base,update",
    ):
        super().__init__()
        self.dim = dim
        self.resolution = resolution
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.use_checkpoint = use_checkpoint
        self.dsde_v2_controller = None
        self.dsde_v3_controller = None
        self.dsde_v4_controller = None
        self.dsde_v5_controller = None
        factory_kwargs = {"device": device, "dtype": dtype}

        block_kwargs = {"use_jit": use_jit}
        if scan_type != "v2":
            block_kwargs.update(
                build_scan_block_kwargs(
                    scan_type=scan_type,
                    patch_side_len=resolution,
                    depth=depth,
                    device=device,
                    extras=0,
                )
            )

        self.blocks = nn.ModuleList(
            [
                create_block(
                    dim,
                    has_text=has_text,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=layer_idx,
                    scan_type=scan_type,
                    drop_path=drop_path_values[layer_idx],
                    **block_kwargs,
                    **factory_kwargs,
                )
                for layer_idx in range(depth)
            ]
        )
        self.stage_norm = (nn.LayerNorm if not rms_norm else RMSNorm)(
            dim, eps=norm_epsilon, **factory_kwargs
        )
        self.output_proj = nn.Linear(dim, dim, **factory_kwargs)
        _wrap_dsde_tail_blocks(
            self.blocks,
            enabled=use_dsde_router,
            num_blocks=dsde_num_blocks,
            dim=dim,
            condition_dim=dim,
            resolution=resolution,
            gamma=dsde_gamma,
            stage_emb_dim=dsde_stage_emb_dim,
            warmup_steps=dsde_warmup_steps,
            balance_loss_weight=dsde_balance_loss_weight,
            random_experts=dsde_random_experts,
            sparse_execute=dsde_sparse_execute,
            device=device,
            dtype=dtype,
        )
        if use_dsde_v2_delta_modulation:
            self.dsde_v2_controller = StageDeltaModulationController(
                condition_dim=dim,
                stage_emb_dim=dsde_v2_stage_emb_dim,
                hidden_dim=dim,
                resolution=resolution,
                gamma=dsde_v2_gamma,
                warmup_steps=dsde_v2_warmup_steps,
                device=device,
                dtype=dtype,
            )
        if use_dsde_v3_dynamics_router:
            self.dsde_v3_controller = StageSSMDynamicsRouter(
                condition_dim=dim,
                stage_emb_dim=dsde_v3_stage_emb_dim,
                hidden_dim=dim,
                resolution=resolution,
                warmup_steps=dsde_v3_warmup_steps,
                warmup_mode=dsde_v3_warmup_mode,
                balance_loss_weight=dsde_v3_balance_loss_weight,
                delta_residual_gamma=dsde_v3_delta_residual_gamma,
                bc_residual_scale=dsde_v3_bc_residual_scale,
                expert_delta_offsets=dsde_v3_expert_delta_offsets,
                expert_b_scales=dsde_v3_expert_b_scales,
                expert_c_scales=dsde_v3_expert_c_scales,
                expert_names=dsde_v3_expert_names,
                device=device,
                dtype=dtype,
            )
        if use_dsde_v4_normalized_dynamics_router:
            self.dsde_v4_controller = StageSSMNormalizedDynamicsRouter(
                condition_dim=dim,
                stage_emb_dim=dsde_v4_stage_emb_dim,
                hidden_dim=dim,
                resolution=resolution,
                warmup_steps=dsde_v4_warmup_steps,
                warmup_mode=dsde_v4_warmup_mode,
                balance_loss_weight=dsde_v4_balance_loss_weight,
                max_delta=dsde_v4_max_delta,
                max_bc_offset=dsde_v4_max_bc_offset,
                delta_scale_init=dsde_v4_delta_scale_init,
                bc_scale_init=dsde_v4_bc_scale_init,
                time_scale_strength=dsde_v4_time_scale_strength,
                load_bias_strength=dsde_v4_load_bias_strength,
                load_bias_ema=dsde_v4_load_bias_ema,
                expert_directions=dsde_v4_expert_directions,
                expert_names=dsde_v4_expert_names,
                device=device,
                dtype=dtype,
            )
        if use_dsde_v5_centered_dynamics_router:
            self.dsde_v5_controller = StageSSMCenteredDynamicsRouter(
                condition_dim=dim,
                stage_emb_dim=dsde_v5_stage_emb_dim,
                hidden_dim=dim,
                resolution=resolution,
                warmup_steps=dsde_v5_warmup_steps,
                warmup_mode=dsde_v5_warmup_mode,
                balance_loss_weight=dsde_v5_balance_loss_weight,
                max_delta_center=dsde_v5_max_delta_center,
                max_delta_width=dsde_v5_max_delta_width,
                max_bc_center=dsde_v5_max_bc_center,
                max_bc_width=dsde_v5_max_bc_width,
                width_scale_init=dsde_v5_width_scale_init,
                time_scale_strength=dsde_v5_time_scale_strength,
                load_bias_strength=dsde_v5_load_bias_strength,
                load_bias_ema=dsde_v5_load_bias_ema,
                expert_anchors=dsde_v5_expert_anchors,
                expert_names=dsde_v5_expert_names,
                device=device,
                dtype=dtype,
            )

    def forward(
        self,
        context_map,
        c,
        text=None,
        t=None,
        dsde_v3_external_logits=None,
        dsde_v3_external_stats=None,
        dsde_v4_external_logits=None,
        dsde_v4_external_stats=None,
        dsde_v5_external_logits=None,
        dsde_v5_external_stats=None,
    ):
        input_tokens = map_to_tokens(context_map)
        residual = None
        hidden_states = input_tokens
        delta_bias_offset = (
            self.dsde_v2_controller(c, t=t)
            if self.dsde_v2_controller is not None
            else None
        )
        b_scale = None
        c_scale = None
        if self.dsde_v3_controller is not None:
            dsde_v3_modulation = self.dsde_v3_controller(
                c,
                t=t,
                external_logits=dsde_v3_external_logits,
                external_stats=dsde_v3_external_stats,
            )
            dsde_v3_delta = dsde_v3_modulation["delta_bias_offset"]
            delta_bias_offset = (
                dsde_v3_delta
                if delta_bias_offset is None
                else delta_bias_offset + dsde_v3_delta
            )
            b_scale = dsde_v3_modulation["b_scale"]
            c_scale = dsde_v3_modulation["c_scale"]
        if self.dsde_v4_controller is not None:
            dsde_v4_modulation = self.dsde_v4_controller(
                c,
                t=t,
                external_logits=dsde_v4_external_logits,
                external_stats=dsde_v4_external_stats,
            )
            dsde_v4_delta = dsde_v4_modulation["delta_bias_offset"]
            delta_bias_offset = (
                dsde_v4_delta
                if delta_bias_offset is None
                else delta_bias_offset + dsde_v4_delta
            )
            b_scale = dsde_v4_modulation["b_scale"]
            c_scale = dsde_v4_modulation["c_scale"]
        if self.dsde_v5_controller is not None:
            dsde_v5_modulation = self.dsde_v5_controller(
                c,
                t=t,
                external_logits=dsde_v5_external_logits,
                external_stats=dsde_v5_external_stats,
            )
            dsde_v5_delta = dsde_v5_modulation["delta_bias_offset"]
            delta_bias_offset = (
                dsde_v5_delta
                if delta_bias_offset is None
                else delta_bias_offset + dsde_v5_delta
            )
            b_scale = dsde_v5_modulation["b_scale"]
            c_scale = dsde_v5_modulation["c_scale"]

        for block in self.blocks:
            if self.use_checkpoint and not isinstance(block, RoutedStateMambaBlock):
                hidden_states, residual = torch.utils.checkpoint.checkpoint(
                    block,
                    hidden_states,
                    residual,
                    c,
                    text,
                    delta_bias_offset=delta_bias_offset,
                    b_scale=b_scale,
                    c_scale=c_scale,
                    use_reentrant=False,
                )
            else:
                if isinstance(block, RoutedStateMambaBlock):
                    hidden_states, residual = block(
                        hidden_states,
                        residual=residual,
                        c=c,
                        text=text,
                        t=t,
                    )
                else:
                    hidden_states, residual = block(
                        hidden_states,
                        residual=residual,
                        c=c,
                        text=text,
                        delta_bias_offset=delta_bias_offset,
                        b_scale=b_scale,
                        c_scale=c_scale,
                    )

        if not self.fused_add_norm:
            residual = hidden_states if residual is None else residual + hidden_states
            stage_hidden = self.stage_norm(
                residual.to(dtype=self.stage_norm.weight.dtype)
            )
        else:
            fused_add_norm_fn = (
                rms_norm_fn
                if isinstance(self.stage_norm, RMSNorm)
                else layer_norm_fn
            )
            stage_hidden = fused_add_norm_fn(
                hidden_states,
                self.stage_norm.weight,
                self.stage_norm.bias,
                eps=self.stage_norm.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
            )

        output_tokens = input_tokens + self.output_proj(stage_hidden)
        output_map = tokens_to_map(output_tokens, context_map.shape[1:3])
        if not bool(getattr(self, "collect_runtime_stats", True)):
            return output_map, {}
        stats = {
            "resolution": int(self.resolution),
            "input_norm": input_tokens.norm(dim=-1).mean().detach(),
            "stage_hidden_norm": stage_hidden.norm(dim=-1).mean().detach(),
            "output_norm": output_tokens.norm(dim=-1).mean().detach(),
        }
        dsde_stats, _ = _collect_dsde_block_stats(self.blocks)
        stats.update(dsde_stats)
        stats.update(_dsde_v2_stats(self.dsde_v2_controller))
        stats.update(_dsde_v3_stats(self.dsde_v3_controller))
        stats.update(_dsde_v4_stats(self.dsde_v4_controller))
        stats.update(_dsde_v5_stats(self.dsde_v5_controller))
        return output_map, stats

class MapWindowMambaResidualProcessor(nn.Module):
    """Run a stack of Mamba blocks inside local windows and stitch the map back."""

    def __init__(
        self,
        dim,
        depth,
        resolution,
        window_size,
        shift_size,
        has_text,
        ssm_cfg,
        norm_epsilon,
        rms_norm,
        residual_in_fp32,
        fused_add_norm,
        drop_path_values,
        scan_type,
        use_jit,
        use_checkpoint,
        device,
        dtype,
        use_dsde_router=False,
        dsde_num_blocks=0,
        dsde_gamma=0.5,
        dsde_stage_emb_dim=None,
        dsde_warmup_steps=30000,
        dsde_balance_loss_weight=0.0,
        dsde_random_experts=False,
        dsde_sparse_execute=True,
        use_dsde_v2_delta_modulation=False,
        dsde_v2_gamma=0.1,
        dsde_v2_warmup_steps=30000,
        dsde_v2_stage_emb_dim=None,
        use_dsde_v3_dynamics_router=False,
        dsde_v3_warmup_steps=30000,
        dsde_v3_warmup_mode="balanced",
        dsde_v3_stage_emb_dim=None,
        dsde_v3_balance_loss_weight=0.0,
        dsde_v3_delta_residual_gamma=0.03,
        dsde_v3_bc_residual_scale=0.05,
        dsde_v3_expert_delta_offsets="-0.05,0.0,0.05",
        dsde_v3_expert_b_scales="0.95,1.0,1.05",
        dsde_v3_expert_c_scales="1.05,1.0,0.95",
        dsde_v3_expert_names="semantic,base,detail",
        use_dsde_v4_normalized_dynamics_router=False,
        dsde_v4_warmup_steps=30000,
        dsde_v4_warmup_mode="balanced",
        dsde_v4_stage_emb_dim=None,
        dsde_v4_balance_loss_weight=0.0,
        dsde_v4_max_delta=0.05,
        dsde_v4_max_bc_offset=0.05,
        dsde_v4_delta_scale_init=0.7,
        dsde_v4_bc_scale_init=1.0,
        dsde_v4_time_scale_strength=0.5,
        dsde_v4_load_bias_strength=0.0,
        dsde_v4_load_bias_ema=0.99,
        dsde_v4_expert_directions="-1,0,1",
        dsde_v4_expert_names="slow,base,fast",
        use_dsde_v5_centered_dynamics_router=False,
        dsde_v5_warmup_steps=30000,
        dsde_v5_warmup_mode="balanced",
        dsde_v5_stage_emb_dim=None,
        dsde_v5_balance_loss_weight=0.0,
        dsde_v5_max_delta_center=0.10,
        dsde_v5_max_delta_width=0.05,
        dsde_v5_max_bc_center=0.05,
        dsde_v5_max_bc_width=0.05,
        dsde_v5_width_scale_init=0.7,
        dsde_v5_time_scale_strength=0.5,
        dsde_v5_load_bias_strength=0.0,
        dsde_v5_load_bias_ema=0.99,
        dsde_v5_expert_anchors="-1,0,1",
        dsde_v5_expert_names="retain,base,update",
    ):
        super().__init__()
        self.dim = dim
        self.resolution = resolution
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.use_checkpoint = use_checkpoint
        self.dsde_v2_controller = None
        self.dsde_v3_controller = None
        self.dsde_v4_controller = None
        self.dsde_v5_controller = None
        if self.window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}")
        if self.window_size > resolution:
            raise ValueError(
                "window_size must not exceed resolution, "
                f"got {self.window_size} > {resolution}"
            )
        if self.shift_size < 0:
            raise ValueError(f"shift_size must be non-negative, got {shift_size}")
        if self.shift_size >= self.window_size:
            raise ValueError(
                "shift_size must be smaller than window_size, "
                f"got {self.shift_size} >= {self.window_size}"
            )
        self.grid_hw = (
            compute_window_grid_size(resolution, self.window_size, self.window_size)[0],
            compute_window_grid_size(resolution, self.window_size, self.window_size)[0],
        )
        self.pad_hw = (
            compute_window_grid_size(resolution, self.window_size, self.window_size)[1],
            compute_window_grid_size(resolution, self.window_size, self.window_size)[1],
        )
        factory_kwargs = {"device": device, "dtype": dtype}

        block_kwargs = {"use_jit": use_jit}
        if scan_type != "v2":
            block_kwargs.update(
                build_scan_block_kwargs(
                    scan_type=scan_type,
                    patch_side_len=self.window_size,
                    depth=depth,
                    device=device,
                    extras=0,
                )
            )

        self.blocks = nn.ModuleList(
            [
                create_block(
                    dim,
                    has_text=has_text,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=layer_idx,
                    scan_type=scan_type,
                    drop_path=drop_path_values[layer_idx],
                    **block_kwargs,
                    **factory_kwargs,
                )
                for layer_idx in range(depth)
            ]
        )
        self.stage_norm = (nn.LayerNorm if not rms_norm else RMSNorm)(
            dim, eps=norm_epsilon, **factory_kwargs
        )
        self.output_proj = nn.Linear(dim, dim, **factory_kwargs)
        _wrap_dsde_tail_blocks(
            self.blocks,
            enabled=use_dsde_router,
            num_blocks=dsde_num_blocks,
            dim=dim,
            condition_dim=dim,
            resolution=resolution,
            gamma=dsde_gamma,
            stage_emb_dim=dsde_stage_emb_dim,
            warmup_steps=dsde_warmup_steps,
            balance_loss_weight=dsde_balance_loss_weight,
            random_experts=dsde_random_experts,
            sparse_execute=dsde_sparse_execute,
            device=device,
            dtype=dtype,
        )
        if use_dsde_v2_delta_modulation:
            self.dsde_v2_controller = StageDeltaModulationController(
                condition_dim=dim,
                stage_emb_dim=dsde_v2_stage_emb_dim,
                hidden_dim=dim,
                resolution=resolution,
                gamma=dsde_v2_gamma,
                warmup_steps=dsde_v2_warmup_steps,
                device=device,
                dtype=dtype,
            )
        if use_dsde_v3_dynamics_router:
            self.dsde_v3_controller = StageSSMDynamicsRouter(
                condition_dim=dim,
                stage_emb_dim=dsde_v3_stage_emb_dim,
                hidden_dim=dim,
                resolution=resolution,
                warmup_steps=dsde_v3_warmup_steps,
                warmup_mode=dsde_v3_warmup_mode,
                balance_loss_weight=dsde_v3_balance_loss_weight,
                delta_residual_gamma=dsde_v3_delta_residual_gamma,
                bc_residual_scale=dsde_v3_bc_residual_scale,
                expert_delta_offsets=dsde_v3_expert_delta_offsets,
                expert_b_scales=dsde_v3_expert_b_scales,
                expert_c_scales=dsde_v3_expert_c_scales,
                expert_names=dsde_v3_expert_names,
                device=device,
                dtype=dtype,
            )
        if use_dsde_v4_normalized_dynamics_router:
            self.dsde_v4_controller = StageSSMNormalizedDynamicsRouter(
                condition_dim=dim,
                stage_emb_dim=dsde_v4_stage_emb_dim,
                hidden_dim=dim,
                resolution=resolution,
                warmup_steps=dsde_v4_warmup_steps,
                warmup_mode=dsde_v4_warmup_mode,
                balance_loss_weight=dsde_v4_balance_loss_weight,
                max_delta=dsde_v4_max_delta,
                max_bc_offset=dsde_v4_max_bc_offset,
                delta_scale_init=dsde_v4_delta_scale_init,
                bc_scale_init=dsde_v4_bc_scale_init,
                time_scale_strength=dsde_v4_time_scale_strength,
                load_bias_strength=dsde_v4_load_bias_strength,
                load_bias_ema=dsde_v4_load_bias_ema,
                expert_directions=dsde_v4_expert_directions,
                expert_names=dsde_v4_expert_names,
                device=device,
                dtype=dtype,
            )
        if use_dsde_v5_centered_dynamics_router:
            self.dsde_v5_controller = StageSSMCenteredDynamicsRouter(
                condition_dim=dim,
                stage_emb_dim=dsde_v5_stage_emb_dim,
                hidden_dim=dim,
                resolution=resolution,
                warmup_steps=dsde_v5_warmup_steps,
                warmup_mode=dsde_v5_warmup_mode,
                balance_loss_weight=dsde_v5_balance_loss_weight,
                max_delta_center=dsde_v5_max_delta_center,
                max_delta_width=dsde_v5_max_delta_width,
                max_bc_center=dsde_v5_max_bc_center,
                max_bc_width=dsde_v5_max_bc_width,
                width_scale_init=dsde_v5_width_scale_init,
                time_scale_strength=dsde_v5_time_scale_strength,
                load_bias_strength=dsde_v5_load_bias_strength,
                load_bias_ema=dsde_v5_load_bias_ema,
                expert_anchors=dsde_v5_expert_anchors,
                expert_names=dsde_v5_expert_names,
                device=device,
                dtype=dtype,
            )

    def _extract_windows(self, context_map):
        b, h, w, c = context_map.shape
        x = context_map
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        x = x.permute(0, 3, 1, 2)
        pad_h, pad_w = self.pad_hw
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        x = x.unfold(2, self.window_size, self.window_size).unfold(
            3, self.window_size, self.window_size
        )
        x = x.permute(0, 2, 3, 4, 5, 1).contiguous()
        out_h, out_w = x.shape[1], x.shape[2]
        windows = x.reshape(b * out_h * out_w, self.window_size * self.window_size, c)
        return windows, (out_h, out_w), (h, w)

    def _merge_windows(self, output_tokens, batch_size, out_hw, original_hw):
        out_h, out_w = out_hw
        merged = output_tokens.reshape(
            batch_size,
            out_h,
            out_w,
            self.window_size,
            self.window_size,
            self.dim,
        )
        merged = merged.permute(0, 5, 1, 3, 2, 4).contiguous()
        merged = merged.reshape(
            batch_size,
            self.dim,
            out_h * self.window_size,
            out_w * self.window_size,
        )
        merged = merged[:, :, : original_hw[0], : original_hw[1]]
        merged = merged.permute(0, 2, 3, 1).contiguous()
        if self.shift_size > 0:
            merged = torch.roll(
                merged, shifts=(self.shift_size, self.shift_size), dims=(1, 2)
            )
        return merged

    def forward(
        self,
        context_map,
        c,
        text=None,
        t=None,
        dsde_v3_external_logits=None,
        dsde_v3_external_stats=None,
        dsde_v4_external_logits=None,
        dsde_v4_external_stats=None,
        dsde_v5_external_logits=None,
        dsde_v5_external_stats=None,
    ):
        input_windows, out_hw, original_hw = self._extract_windows(context_map)
        residual = None
        hidden_states = input_windows
        repeated_c = c.repeat_interleave(out_hw[0] * out_hw[1], dim=0)
        repeated_text = (
            text.repeat_interleave(out_hw[0] * out_hw[1], dim=0)
            if text is not None
            else None
        )
        repeated_t = (
            t.repeat_interleave(out_hw[0] * out_hw[1], dim=0)
            if t is not None
            else None
        )
        repeated_dsde_v3_external_logits = (
            dsde_v3_external_logits.repeat_interleave(out_hw[0] * out_hw[1], dim=0)
            if dsde_v3_external_logits is not None
            else None
        )
        repeated_dsde_v4_external_logits = (
            dsde_v4_external_logits.repeat_interleave(out_hw[0] * out_hw[1], dim=0)
            if dsde_v4_external_logits is not None
            else None
        )
        repeated_dsde_v5_external_logits = (
            dsde_v5_external_logits.repeat_interleave(out_hw[0] * out_hw[1], dim=0)
            if dsde_v5_external_logits is not None
            else None
        )
        delta_bias_offset = (
            self.dsde_v2_controller(repeated_c, t=repeated_t)
            if self.dsde_v2_controller is not None
            else None
        )
        b_scale = None
        c_scale = None
        if self.dsde_v3_controller is not None:
            dsde_v3_modulation = self.dsde_v3_controller(
                repeated_c,
                t=repeated_t,
                external_logits=repeated_dsde_v3_external_logits,
                external_stats=dsde_v3_external_stats,
            )
            dsde_v3_delta = dsde_v3_modulation["delta_bias_offset"]
            delta_bias_offset = (
                dsde_v3_delta
                if delta_bias_offset is None
                else delta_bias_offset + dsde_v3_delta
            )
            b_scale = dsde_v3_modulation["b_scale"]
            c_scale = dsde_v3_modulation["c_scale"]
        if self.dsde_v4_controller is not None:
            dsde_v4_modulation = self.dsde_v4_controller(
                repeated_c,
                t=repeated_t,
                external_logits=repeated_dsde_v4_external_logits,
                external_stats=dsde_v4_external_stats,
            )
            dsde_v4_delta = dsde_v4_modulation["delta_bias_offset"]
            delta_bias_offset = (
                dsde_v4_delta
                if delta_bias_offset is None
                else delta_bias_offset + dsde_v4_delta
            )
            b_scale = dsde_v4_modulation["b_scale"]
            c_scale = dsde_v4_modulation["c_scale"]
        if self.dsde_v5_controller is not None:
            dsde_v5_modulation = self.dsde_v5_controller(
                repeated_c,
                t=repeated_t,
                external_logits=repeated_dsde_v5_external_logits,
                external_stats=dsde_v5_external_stats,
            )
            dsde_v5_delta = dsde_v5_modulation["delta_bias_offset"]
            delta_bias_offset = (
                dsde_v5_delta
                if delta_bias_offset is None
                else delta_bias_offset + dsde_v5_delta
            )
            b_scale = dsde_v5_modulation["b_scale"]
            c_scale = dsde_v5_modulation["c_scale"]

        for block in self.blocks:
            if self.use_checkpoint and not isinstance(block, RoutedStateMambaBlock):
                hidden_states, residual = torch.utils.checkpoint.checkpoint(
                    block,
                    hidden_states,
                    residual,
                    repeated_c,
                    repeated_text,
                    delta_bias_offset=delta_bias_offset,
                    b_scale=b_scale,
                    c_scale=c_scale,
                    use_reentrant=False,
                )
            elif isinstance(block, RoutedStateMambaBlock):
                hidden_states, residual = block(
                    hidden_states,
                    residual=residual,
                    c=repeated_c,
                    text=repeated_text,
                    t=repeated_t,
                )
            else:
                hidden_states, residual = block(
                    hidden_states,
                    residual=residual,
                    c=repeated_c,
                    text=repeated_text,
                    delta_bias_offset=delta_bias_offset,
                    b_scale=b_scale,
                    c_scale=c_scale,
                )

        if not self.fused_add_norm:
            residual = hidden_states if residual is None else residual + hidden_states
            stage_hidden = self.stage_norm(
                residual.to(dtype=self.stage_norm.weight.dtype)
            )
        else:
            fused_add_norm_fn = (
                rms_norm_fn if isinstance(self.stage_norm, RMSNorm) else layer_norm_fn
            )
            stage_hidden = fused_add_norm_fn(
                hidden_states,
                self.stage_norm.weight,
                self.stage_norm.bias,
                eps=self.stage_norm.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
            )

        output_tokens = input_windows + self.output_proj(stage_hidden)
        output_map = self._merge_windows(
            output_tokens, context_map.shape[0], out_hw, original_hw
        )
        if not bool(getattr(self, "collect_runtime_stats", True)):
            return output_map, {}
        stats = {
            "resolution": int(self.resolution),
            "window_size": int(self.window_size),
            "shift_size": int(self.shift_size),
            "uses_local_window_mamba": 1.0,
            "input_norm": input_windows.norm(dim=-1).mean().detach(),
            "stage_hidden_norm": stage_hidden.norm(dim=-1).mean().detach(),
            "output_norm": output_tokens.norm(dim=-1).mean().detach(),
        }
        dsde_stats, _ = _collect_dsde_block_stats(self.blocks)
        stats.update(dsde_stats)
        stats.update(_dsde_v2_stats(self.dsde_v2_controller))
        stats.update(_dsde_v3_stats(self.dsde_v3_controller))
        stats.update(_dsde_v4_stats(self.dsde_v4_controller))
        stats.update(_dsde_v5_stats(self.dsde_v5_controller))
        return output_map, stats

class StageConditionalScanTypeRouter(nn.Module):
    """Shared sparse router over scan-type experts conditioned on timestep + stage."""

    def __init__(
        self,
        stage_resolutions,
        condition_dim,
        scan_types,
        hidden_dim,
        warmup_steps,
        transition_steps,
        transition_top_k,
        exploration_prob,
        exploration_decay_steps,
        temperature,
        usage_floor,
        balance_loss_weight,
        device,
        dtype,
    ):
        super().__init__()
        self.stage_resolutions = [int(resolution) for resolution in stage_resolutions]
        self.stage_to_index = {
            int(resolution): idx for idx, resolution in enumerate(self.stage_resolutions)
        }
        self.scan_types = tuple(str(scan_type).strip() for scan_type in scan_types)
        if len(self.scan_types) < 2:
            raise ValueError("scan_type_router_experts must contain at least 2 experts")
        self.num_experts = len(self.scan_types)
        self.condition_dim = int(condition_dim)
        hidden_dim = self.condition_dim if hidden_dim is None else int(hidden_dim)
        self.warmup_steps = int(warmup_steps)
        self.transition_steps = int(transition_steps)
        self.transition_top_k = int(transition_top_k)
        self.exploration_prob = float(exploration_prob)
        self.exploration_decay_steps = int(exploration_decay_steps)
        self.temperature = float(temperature)
        self.usage_floor = float(usage_floor)
        self.balance_loss_weight = float(balance_loss_weight)
        if self.warmup_steps < 0:
            raise ValueError(
                f"scan_type_router_warmup_steps must be non-negative, got {warmup_steps}"
            )
        if self.transition_steps < 0:
            raise ValueError(
                "scan_type_router_transition_steps must be non-negative, "
                f"got {transition_steps}"
            )
        if not 1 <= self.transition_top_k <= self.num_experts:
            raise ValueError(
                "scan_type_router_transition_top_k must be in "
                f"[1, {self.num_experts}], got {transition_top_k}"
            )
        if not 0.0 <= self.exploration_prob <= 1.0:
            raise ValueError(
                "scan_type_router_exploration_prob must be in [0, 1], "
                f"got {exploration_prob}"
            )
        if self.exploration_decay_steps < 0:
            raise ValueError(
                "scan_type_router_exploration_decay_steps must be non-negative, "
                f"got {exploration_decay_steps}"
            )
        if self.temperature <= 0.0:
            raise ValueError(
                f"scan_type_router_temperature must be positive, got {temperature}"
            )
        if not 0.0 <= self.usage_floor < 1.0:
            raise ValueError(
                f"scan_type_router_usage_floor must be in [0, 1), got {usage_floor}"
            )
        if self.balance_loss_weight < 0.0:
            raise ValueError(
                "scan_type_router_balance_loss_weight must be non-negative, "
                f"got {balance_loss_weight}"
            )
        factory_kwargs = {"device": device, "dtype": dtype}
        self.stage_embedding = nn.Embedding(
            len(self.stage_resolutions),
            self.condition_dim,
            **factory_kwargs,
        )
        self.input_norm = nn.LayerNorm(self.condition_dim, eps=1e-6, **factory_kwargs)
        self.gate = nn.Sequential(
            nn.Linear(self.condition_dim, hidden_dim, **factory_kwargs),
            nn.GELU(),
            nn.Linear(hidden_dim, self.num_experts, **factory_kwargs),
        )
        nn.init.normal_(self.stage_embedding.weight, std=0.02)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.register_buffer(
            "routing_updates",
            torch.zeros((), device=device, dtype=torch.long),
        )
        self.register_buffer(
            "stage_routing_updates",
            torch.zeros(len(self.stage_resolutions), device=device, dtype=torch.long),
        )

    def _exploration_probability(self, stage_updates):
        if self.exploration_prob <= 0.0:
            return 0.0
        updates_after_warmup = max(0, int(stage_updates) - self.warmup_steps)
        if self.exploration_decay_steps <= 0:
            return self.exploration_prob
        remaining = max(
            0.0,
            1.0
            - float(updates_after_warmup)
            / float(max(1, self.exploration_decay_steps)),
        )
        return self.exploration_prob * remaining

    def _balanced_sparse_assignment(self, batch_size, device, offset=0):
        assignment = torch.arange(batch_size, device=device) % self.num_experts
        offset = int(offset) % self.num_experts
        assignment = (assignment + offset) % self.num_experts
        if batch_size > 1:
            assignment = assignment[torch.randperm(batch_size, device=device)]
        return assignment

    def _balanced_sparse_mask(self, batch_size, device, top_k, offset=0):
        top_k = int(top_k)
        base = torch.arange(batch_size, device=device).unsqueeze(1)
        expert_offsets = torch.arange(top_k, device=device).unsqueeze(0)
        selected = (base + expert_offsets + int(offset)) % self.num_experts
        mask = torch.zeros(
            batch_size,
            self.num_experts,
            device=device,
            dtype=torch.bool,
        )
        mask.scatter_(1, selected, True)
        if batch_size > 1:
            mask = mask[torch.randperm(batch_size, device=device)]
        return mask

    def forward(self, condition, resolution):
        resolution = int(resolution)
        if resolution not in self.stage_to_index:
            raise RuntimeError(
                f"scan type router received unsupported resolution {resolution}; "
                f"valid={self.stage_resolutions}"
            )
        stage_index = torch.full(
            (condition.shape[0],),
            self.stage_to_index[resolution],
            device=condition.device,
            dtype=torch.long,
        )
        stage_position = self.stage_to_index[resolution]
        stage_updates = int(self.stage_routing_updates[stage_position].item())
        router_input = condition + self.stage_embedding(stage_index)
        logits = self.gate(self.input_norm(router_input))
        probabilities = torch.softmax(logits / self.temperature, dim=-1)

        warmup_active = self.training and stage_updates < self.warmup_steps
        transition_active = (
            self.training
            and not warmup_active
            and self.transition_steps > 0
            and stage_updates < self.warmup_steps + self.transition_steps
            and self.transition_top_k > 1
        )
        route_top_k = self.transition_top_k if transition_active else 1
        selected_indices = torch.argmax(probabilities, dim=-1)
        selected_mask = torch.zeros_like(probabilities, dtype=torch.bool)
        random_route_mask = torch.zeros(
            probabilities.shape[0],
            device=probabilities.device,
            dtype=torch.bool,
        )
        exploration_probability = 0.0
        if warmup_active:
            selected_indices = self._balanced_sparse_assignment(
                selected_indices.shape[0],
                selected_indices.device,
                offset=stage_updates,
            )
            selected_mask.scatter_(1, selected_indices.unsqueeze(1), True)
            random_route_mask = torch.ones_like(random_route_mask, dtype=torch.bool)
        else:
            exploration_probability = (
                self._exploration_probability(stage_updates) if self.training else 0.0
            )
            if transition_active:
                topk_scores = probabilities
                if self.training:
                    # Avoid deterministic starvation when all logits are tied at
                    # the start of the transition phase.
                    topk_scores = topk_scores + torch.rand_like(topk_scores) * 1e-6
                topk_indices = torch.topk(
                    topk_scores,
                    k=route_top_k,
                    dim=-1,
                ).indices
                selected_indices = topk_indices[:, 0]
                selected_mask.scatter_(1, topk_indices, True)
                if exploration_probability > 0.0:
                    random_route_mask = (
                        torch.rand(
                            selected_indices.shape,
                            device=selected_indices.device,
                        )
                        < exploration_probability
                    )
                    balanced_mask = self._balanced_sparse_mask(
                        selected_indices.shape[0],
                        selected_indices.device,
                        route_top_k,
                        offset=stage_updates,
                    )
                    selected_mask = torch.where(
                        random_route_mask.unsqueeze(1),
                        balanced_mask,
                        selected_mask,
                    )
                    selected_indices = selected_mask.float().argmax(dim=-1)
            else:
                if exploration_probability > 0.0:
                    random_route_mask = (
                        torch.rand(
                            selected_indices.shape,
                            device=selected_indices.device,
                        )
                        < exploration_probability
                    )
                    random_indices = self._balanced_sparse_assignment(
                        selected_indices.shape[0],
                        selected_indices.device,
                        offset=stage_updates,
                    )
                    selected_indices = torch.where(
                        random_route_mask, random_indices, selected_indices
                    )
                selected_mask.scatter_(1, selected_indices.unsqueeze(1), True)

        if transition_active:
            hard_weights = probabilities * selected_mask.to(dtype=probabilities.dtype)
            hard_weights = hard_weights / hard_weights.sum(dim=-1, keepdim=True).clamp_min(
                1e-6
            )
        else:
            hard_weights = selected_mask.to(dtype=probabilities.dtype)
        if warmup_active:
            router_weights = hard_weights
        else:
            router_weights = hard_weights + probabilities - probabilities.detach()

        usage = probabilities.mean(dim=0)
        if warmup_active or transition_active:
            floor = min(
                max(self.usage_floor, 1.0 / float(self.num_experts)),
                1.0 - 1e-6,
            )
        else:
            floor = self.usage_floor
        floor_penalty = F.relu(floor - usage).pow(2).mean()
        aux_loss = self.balance_loss_weight * floor_penalty
        if self.training:
            with torch.no_grad():
                self.routing_updates.add_(1)
                self.stage_routing_updates[stage_position].add_(1)

        stats = {
            "resolution": int(resolution),
            "uses_scan_type_router": 1.0,
            "scan_router_warmup_active": float(warmup_active),
            "scan_router_transition_active": float(transition_active),
            "scan_router_top_k": float(route_top_k),
            "scan_router_exploration_probability": float(exploration_probability),
            "scan_router_random_route_fraction": random_route_mask.float().mean().detach(),
            "scan_router_usage_floor_loss": floor_penalty.detach(),
            "scan_router_aux_loss": aux_loss.detach(),
            "scan_router_routing_updates": self.routing_updates.detach().float(),
            "scan_router_stage_routing_updates": self.stage_routing_updates[
                stage_position
            ]
            .detach()
            .float(),
            "_scan_router_aux_loss_tensor": aux_loss,
        }
        for idx, scan_type in enumerate(self.scan_types):
            stats[f"scan_{scan_type}_prob"] = probabilities[:, idx].mean().detach()
            stats[f"scan_{scan_type}_weight"] = router_weights[:, idx].mean().detach()
            stats[f"scan_{scan_type}_selected"] = (
                selected_mask[:, idx].float().mean().detach()
            )
        return router_weights, probabilities, selected_indices, selected_mask, stats

class SparseScanTypeRoutedMambaProcessor(nn.Module):
    """Stage processor that sparsely selects one scan-type Mamba expert per sample."""

    def __init__(
        self,
        dim,
        depth,
        resolution,
        scan_types,
        window_size,
        shift_size,
        has_text,
        ssm_cfg,
        norm_epsilon,
        rms_norm,
        residual_in_fp32,
        fused_add_norm,
        drop_path_values,
        use_jit,
        use_checkpoint,
        device,
        dtype,
    ):
        super().__init__()
        self.resolution = int(resolution)
        self.scan_types = tuple(str(scan_type).strip() for scan_type in scan_types)
        self.scan_experts = nn.ModuleDict()
        for scan_type in self.scan_types:
            processor_cls = (
                MapWindowMambaResidualProcessor
                if int(window_size) > 0
                else MapMambaResidualProcessor
            )
            processor_kwargs = dict(
                dim=dim,
                depth=depth,
                resolution=resolution,
                has_text=has_text,
                ssm_cfg=ssm_cfg,
                norm_epsilon=norm_epsilon,
                rms_norm=rms_norm,
                residual_in_fp32=residual_in_fp32,
                fused_add_norm=fused_add_norm,
                drop_path_values=drop_path_values,
                scan_type=scan_type,
                use_jit=use_jit,
                use_checkpoint=use_checkpoint,
                device=device,
                dtype=dtype,
            )
            if processor_cls is MapWindowMambaResidualProcessor:
                processor_kwargs.update(
                    window_size=int(window_size),
                    shift_size=int(shift_size),
                )
            self.scan_experts[scan_type] = processor_cls(**processor_kwargs)

    def forward(
        self,
        context_map,
        c,
        text=None,
        router_weights=None,
        probabilities=None,
        selected_indices=None,
        selected_mask=None,
        router_stats=None,
    ):
        if router_weights is None or probabilities is None or selected_indices is None:
            raise RuntimeError(
                "SparseScanTypeRoutedMambaProcessor requires router outputs"
            )
        if selected_mask is None:
            selected_mask = F.one_hot(
                selected_indices,
                num_classes=len(self.scan_types),
            ).to(dtype=torch.bool)
        del probabilities, selected_indices
        output = context_map.new_zeros(context_map.shape)
        expert_output_norms = {}
        for expert_idx, scan_type in enumerate(self.scan_types):
            selected = selected_mask[:, expert_idx]
            if selected.any():
                selected_text = text[selected] if text is not None else None
                expert_output, expert_stats = self.scan_experts[scan_type](
                    context_map[selected],
                    c[selected],
                    text=selected_text,
                )
                expert_weight = router_weights[selected, expert_idx].to(
                    dtype=expert_output.dtype
                ).view(-1, 1, 1, 1)
                output[selected] = output[selected] + (
                    expert_output * expert_weight
                ).to(dtype=output.dtype)
                expert_output_norms[scan_type] = expert_stats["output_norm"].detach()
            else:
                zero_touch = output.sum() * 0.0
                for param in self.scan_experts[scan_type].parameters():
                    zero_touch = zero_touch + param.sum() * 0.0
                output = output + zero_touch
                expert_output_norms[scan_type] = context_map.new_tensor(0.0).detach()
        stats = {
            "resolution": int(self.resolution),
            "uses_scan_type_router": 1.0,
            "output_norm": output.norm(dim=-1).mean().detach(),
        }
        if router_stats:
            stats.update(router_stats)
        for scan_type, output_norm in expert_output_norms.items():
            stats[f"scan_{scan_type}_output_norm"] = output_norm
        return output, stats

class DepthwiseSeparableConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            device=device,
            dtype=dtype,
        )
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            device=device,
            dtype=dtype,
        )

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

def make_spatial_conv2d(
    in_channels,
    out_channels,
    *,
    kernel_size=3,
    stride=1,
    padding=1,
    conv_type="standard",
    device=None,
    dtype=None,
):
    if conv_type == "standard":
        return nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            device=device,
            dtype=dtype,
        )
    if conv_type == "separable":
        return DepthwiseSeparableConv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            device=device,
            dtype=dtype,
        )
    raise ValueError(f"Unsupported conv_type: {conv_type}")

class NHWCConvStack(nn.Module):
    """Light map conv stack for NHWC tensors; one depth means one spatial conv."""

    def __init__(
        self,
        channels,
        depth,
        conv_type="standard",
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.use_fused_groupnorm_gelu = False
        self.depth = int(depth)
        if self.depth < 0:
            raise ValueError(f"NHWCConvStack depth must be non-negative, got {depth}")
        self.norms = nn.ModuleList()
        self.convs = nn.ModuleList()
        for _ in range(self.depth):
            self.norms.append(nn.GroupNorm(1, channels, eps=1e-6).to(device).to(dtype))
            self.convs.append(
                make_spatial_conv2d(
                    channels,
                    channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    conv_type=conv_type,
                    device=device,
                    dtype=dtype,
                )
            )

    def forward(self, x):
        if self.depth == 0:
            return x
        start_idx = 0
        if self.use_fused_groupnorm_gelu:
            x, activated = fused_nhwc_group_norm_gelu_to_nchw(
                x,
                self.norms[0],
                enabled=True,
            )
            x = x + self.convs[0](activated)
            start_idx = 1
        else:
            x = x.permute(0, 3, 1, 2).contiguous()
        for norm, conv in zip(self.norms[start_idx:], self.convs[start_idx:]):
            x = x + conv(
                fused_group_norm_gelu(
                    x,
                    norm,
                    enabled=self.use_fused_groupnorm_gelu,
                )
            )
        return x.permute(0, 2, 3, 1).contiguous()

class LearnedDownsample2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        stride,
        use_premix,
        premix_depth,
        conv_type,
        device,
        dtype,
    ):
        super().__init__()
        self.use_fused_groupnorm_gelu = False
        self.stride = stride
        self.use_premix = use_premix
        self.premix_depth = int(premix_depth)
        self.conv_type = conv_type
        if self.use_premix and self.premix_depth == 0:
            self.premix_norm = nn.GroupNorm(1, in_channels, eps=1e-6).to(device).to(dtype)
            self.premix_conv = make_spatial_conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                conv_type=conv_type,
                device=device,
                dtype=dtype,
            )
        else:
            self.premix_norm = None
            self.premix_conv = None
        self.premix_blocks = nn.ModuleList(
            [
                ConvResidualBlock2d(
                    in_channels,
                    in_channels,
                    conv_type=conv_type,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(self.premix_depth if self.use_premix else 0)
            ]
        )
        self.downsample_norm = nn.GroupNorm(1, in_channels, eps=1e-6).to(device).to(dtype)
        self.conv = make_spatial_conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            conv_type=conv_type,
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

    def forward(self, context_map):
        x = context_map.permute(0, 3, 1, 2).contiguous()
        residual = F.avg_pool2d(x, kernel_size=self.stride, stride=self.stride)
        residual = self.skip(residual)
        if self.premix_conv is not None:
            x = self.premix_conv(
                fused_group_norm_gelu(
                    x,
                    self.premix_norm,
                    enabled=self.use_fused_groupnorm_gelu,
                )
            )
        for block in self.premix_blocks:
            x = block(x)
        x = self.conv(
            fused_group_norm_gelu(
                x,
                self.downsample_norm,
                enabled=self.use_fused_groupnorm_gelu,
            )
        )
        if x.shape[-2:] != residual.shape[-2:]:
            residual = F.interpolate(residual, size=x.shape[-2:], mode="nearest")
        x = x + residual
        return x.permute(0, 2, 3, 1).contiguous()

class PhaseFoldMLPDownsample2d(nn.Module):
    """Fold each 2x2 phase neighborhood into channels, then compress with an MLP."""

    def __init__(
        self,
        in_channels,
        out_channels,
        stride,
        use_premix,
        premix_depth,
        premix_conv_type,
        device,
        dtype,
    ):
        super().__init__()
        self.stride = int(stride)
        if self.stride != 2:
            raise ValueError(
                "PhaseFoldMLPDownsample2d currently supports stride=2 only, "
                f"got {stride}"
            )
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.use_premix = bool(use_premix)
        self.premix_depth = int(premix_depth)
        self.premix_conv_type = str(premix_conv_type)
        if self.use_premix and self.premix_depth == 0:
            self.premix_norm = nn.GroupNorm(1, self.in_channels, eps=1e-6).to(device).to(dtype)
            self.premix_conv = make_spatial_conv2d(
                self.in_channels,
                self.in_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                conv_type=self.premix_conv_type,
                device=device,
                dtype=dtype,
            )
        else:
            self.premix_norm = None
            self.premix_conv = None
        self.premix_blocks = nn.ModuleList(
            [
                ConvResidualBlock2d(
                    self.in_channels,
                    self.in_channels,
                    conv_type=self.premix_conv_type,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(self.premix_depth if self.use_premix else 0)
            ]
        )
        folded_channels = self.in_channels * self.stride * self.stride
        hidden_channels = folded_channels // 2
        self.fold_norm = nn.LayerNorm(
            folded_channels,
            eps=1e-6,
            device=device,
            dtype=dtype,
        )
        self.compress = nn.Sequential(
            nn.Linear(
                folded_channels,
                hidden_channels,
                device=device,
                dtype=dtype,
            ),
            nn.GELU(),
            nn.Linear(
                hidden_channels,
                self.out_channels,
                device=device,
                dtype=dtype,
            ),
        )
        self.skip = (
            nn.Identity()
            if self.in_channels == self.out_channels
            else nn.Linear(
                self.in_channels,
                self.out_channels,
                device=device,
                dtype=dtype,
            )
        )

    def forward(self, context_map):
        height, width = context_map.shape[1:3]
        if height % self.stride != 0 or width % self.stride != 0:
            raise ValueError(
                "PhaseFoldMLPDownsample2d requires spatial dimensions divisible "
                f"by {self.stride}, got {(height, width)}"
            )
        x = context_map.permute(0, 3, 1, 2).contiguous()
        if self.premix_conv is not None:
            x = self.premix_conv(F.gelu(self.premix_norm(x)))
        for block in self.premix_blocks:
            x = block(x)
        folded = F.pixel_unshuffle(x, self.stride)
        folded = folded.permute(0, 2, 3, 1).contiguous()
        compressed = self.compress(self.fold_norm(folded))
        residual = F.avg_pool2d(
            x,
            kernel_size=self.stride,
            stride=self.stride,
        )
        residual = residual.permute(0, 2, 3, 1).contiguous()
        return compressed + self.skip(residual)

class PhaseFoldCMRDownsample2d(nn.Module):
    """Route phase-fold compression through semantic/base/detail MLP experts."""

    def __init__(
        self,
        in_channels,
        out_channels,
        stride,
        use_premix,
        premix_depth,
        premix_conv_type,
        condition_dim,
        hidden_multipliers,
        routing_mode,
        temperature,
        balance_loss_weight,
        logit_l2_weight,
        expert_names=None,
        use_feature_stats=True,
        warmup_steps=0,
        expert_conv_depths=None,
        expert_conv_type="separable",
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.stride = int(stride)
        if self.stride != 2:
            raise ValueError(
                "PhaseFoldCMRDownsample2d currently supports stride=2 only, "
                f"got {stride}"
            )
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.condition_dim = int(condition_dim)
        self.temperature = float(temperature)
        self.balance_loss_weight = float(balance_loss_weight)
        self.logit_l2_weight = float(logit_l2_weight)
        self.use_feature_stats = parse_bool_value(use_feature_stats)
        self.warmup_steps = int(warmup_steps)
        self.routing_mode = str(routing_mode).strip().lower()
        if self.routing_mode in {"hard", "top1", "top_1", "straight_through"}:
            self.routing_mode = "hard"
        elif self.routing_mode in {"soft", "mixture", "weighted"}:
            self.routing_mode = "soft"
        else:
            raise ValueError(
                "phase_fold_cmr_routing_mode must be 'hard' or 'soft', "
                f"got {routing_mode!r}"
            )
        parsed_expert_names = parse_csv_spec(expert_names)
        self.expert_names = tuple(
            parsed_expert_names if parsed_expert_names else ("semantic", "base", "detail")
        )
        self.hidden_multipliers = tuple(float(value) for value in hidden_multipliers)
        self.expert_conv_depths = tuple(
            self._parse_expert_conv_depths(
                expert_conv_depths,
                len(self.expert_names),
            )
        )
        self.expert_conv_type = str(expert_conv_type).strip().lower()
        if len(self.hidden_multipliers) != len(self.expert_names):
            raise ValueError(
                "phase_fold_cmr_hidden_multipliers must match expert count, "
                f"got multipliers={self.hidden_multipliers}, "
                f"expert_names={self.expert_names}"
            )
        if len(self.expert_conv_depths) != len(self.expert_names):
            raise ValueError(
                "phase_fold_cmr_expert_conv_depths must match expert count, "
                f"got depths={self.expert_conv_depths}, "
                f"expert_names={self.expert_names}"
            )
        if self.temperature <= 0:
            raise ValueError(
                f"phase_fold_cmr_temperature must be positive, got {temperature}"
            )
        if self.warmup_steps < 0:
            raise ValueError(
                f"phase_fold_cmr_warmup_steps must be non-negative, got {warmup_steps}"
            )

        self.use_premix = bool(use_premix)
        self.premix_depth = int(premix_depth)
        self.premix_conv_type = str(premix_conv_type)
        if self.use_premix and self.premix_depth == 0:
            self.premix_norm = nn.GroupNorm(1, self.in_channels, eps=1e-6).to(device).to(dtype)
            self.premix_conv = make_spatial_conv2d(
                self.in_channels,
                self.in_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                conv_type=self.premix_conv_type,
                device=device,
                dtype=dtype,
            )
        else:
            self.premix_norm = None
            self.premix_conv = None
        self.premix_blocks = nn.ModuleList(
            [
                ConvResidualBlock2d(
                    self.in_channels,
                    self.in_channels,
                    conv_type=self.premix_conv_type,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(self.premix_depth if self.use_premix else 0)
            ]
        )

        folded_channels = self.in_channels * self.stride * self.stride
        self.folded_channels = folded_channels
        self.fold_norm = nn.LayerNorm(
            folded_channels,
            eps=1e-6,
            device=device,
            dtype=dtype,
        )
        self.experts = nn.ModuleList()
        for multiplier in self.hidden_multipliers:
            hidden_channels = max(1, int(round(self.out_channels * multiplier)))
            self.experts.append(
                nn.Sequential(
                    nn.Linear(
                        folded_channels,
                        hidden_channels,
                        device=device,
                        dtype=dtype,
                    ),
                    nn.GELU(),
                    nn.Linear(
                        hidden_channels,
                        self.out_channels,
                        device=device,
                        dtype=dtype,
                    ),
                )
            )
        self.expert_post_convs = nn.ModuleList(
            [
                NHWCConvStack(
                    self.out_channels,
                    depth=depth,
                    conv_type=self.expert_conv_type,
                    device=device,
                    dtype=dtype,
                )
                for depth in self.expert_conv_depths
            ]
        )
        self.skip = (
            nn.Identity()
            if self.in_channels == self.out_channels
            else nn.Linear(
                self.in_channels,
                self.out_channels,
                device=device,
                dtype=dtype,
            )
        )

        stats_dim = folded_channels * 3
        gate_hidden_dim = max(self.condition_dim, self.out_channels)
        self.condition_norm = nn.LayerNorm(
            self.condition_dim,
            eps=1e-6,
            device=device,
            dtype=dtype,
        )
        self.stats_norm = nn.LayerNorm(
            stats_dim,
            eps=1e-6,
            device=device,
            dtype=dtype,
        )
        self.condition_proj = nn.Linear(
            self.condition_dim,
            gate_hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.stats_proj = nn.Linear(
            stats_dim,
            gate_hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.gate_head = nn.Linear(
            gate_hidden_dim,
            len(self.expert_names),
            device=device,
            dtype=dtype,
        )
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)
        self.register_buffer(
            "routing_updates",
            torch.zeros((), dtype=torch.long, device=device),
            persistent=False,
        )

    @staticmethod
    def _parse_hidden_multipliers(hidden_multipliers):
        if isinstance(hidden_multipliers, str):
            values = [
                float(part.strip())
                for part in hidden_multipliers.split(",")
                if part.strip()
            ]
        else:
            values = [float(value) for value in hidden_multipliers]
        return values

    @staticmethod
    def _parse_expert_conv_depths(expert_conv_depths, expert_count):
        if expert_conv_depths is None:
            return [0 for _ in range(expert_count)]
        if isinstance(expert_conv_depths, str):
            text = expert_conv_depths.strip()
            if not text or text.lower() in {"none", "null"}:
                return [0 for _ in range(expert_count)]
            values = [int(part.strip()) for part in text.split(",") if part.strip()]
        else:
            values = [int(value) for value in expert_conv_depths]
        if any(value < 0 for value in values):
            raise ValueError(
                f"phase_fold_cmr_expert_conv_depths must be non-negative, got {values}"
            )
        return values

    def _balanced_sparse_assignment(self, batch_size, device):
        offset = int(self.routing_updates.item()) % len(self.expert_names)
        assignment = torch.arange(batch_size, device=device) % len(self.expert_names)
        assignment = (assignment + offset) % len(self.expert_names)
        if batch_size > 1:
            assignment = assignment[torch.randperm(batch_size, device=device)]
        return assignment

    def forward(
        self,
        context_map,
        condition=None,
        external_logits=None,
        channel_gate=None,
    ):
        return_stats = condition is not None or external_logits is not None
        height, width = context_map.shape[1:3]
        if height % self.stride != 0 or width % self.stride != 0:
            raise ValueError(
                "PhaseFoldCMRDownsample2d requires spatial dimensions divisible "
                f"by {self.stride}, got {(height, width)}"
            )
        x = context_map.permute(0, 3, 1, 2).contiguous()
        if channel_gate is not None:
            if channel_gate.dim() != 2 or channel_gate.shape[-1] != x.shape[1]:
                raise ValueError(
                    "phase-fold CMR channel_gate must have shape [batch, channels], "
                    f"got {tuple(channel_gate.shape)} for channels={x.shape[1]}"
                )
            x = x * channel_gate.to(dtype=x.dtype).view(x.shape[0], x.shape[1], 1, 1)
        if self.premix_conv is not None:
            x = self.premix_conv(F.gelu(self.premix_norm(x)))
        for block in self.premix_blocks:
            x = block(x)
        folded = F.pixel_unshuffle(x, self.stride)
        folded = folded.permute(0, 2, 3, 1).contiguous()
        folded = self.fold_norm(folded)

        if self.use_feature_stats:
            folded_stats = torch.cat(
                [
                    folded.mean(dim=(1, 2)),
                    folded.std(dim=(1, 2), unbiased=False),
                    folded.abs().mean(dim=(1, 2)),
                ],
                dim=-1,
            )
        else:
            folded_stats = folded.new_zeros((folded.shape[0], self.folded_channels * 3))
        if condition is None:
            condition = folded.new_zeros((folded.shape[0], self.condition_dim))
        condition_features = self.condition_proj(self.condition_norm(condition))
        stats_features = self.stats_proj(self.stats_norm(folded_stats))
        gate_hidden = F.gelu(
            condition_features
            + (stats_features if self.use_feature_stats else 0.0)
        )
        if external_logits is None:
            gate_logits = self.gate_head(gate_hidden)
        else:
            if external_logits.dim() != 2 or external_logits.shape[-1] != len(self.expert_names):
                raise ValueError(
                    "phase-fold CMR external_logits must have shape [batch, 3], "
                    f"got {tuple(external_logits.shape)}"
            )
            gate_logits = external_logits.to(dtype=folded.dtype)
        gate_probabilities = F.softmax(gate_logits / self.temperature, dim=-1)
        warmup_active = (
            self.training
            and external_logits is None
            and self.warmup_steps > 0
            and int(self.routing_updates.item()) < self.warmup_steps
        )
        if warmup_active:
            selected_indices = self._balanced_sparse_assignment(
                gate_logits.shape[0],
                gate_logits.device,
            )
        else:
            selected_indices = torch.argmax(gate_logits, dim=-1)
        selected_mask = F.one_hot(
            selected_indices,
            num_classes=len(self.expert_names),
        ).to(dtype=torch.bool)
        if self.routing_mode == "hard":
            hard_weights = selected_mask.to(dtype=gate_probabilities.dtype)
            gate_weights = hard_weights + gate_probabilities - gate_probabilities.detach()
        else:
            gate_weights = gate_probabilities
        if self.training and external_logits is None:
            with torch.no_grad():
                self.routing_updates.add_(1)

        if self.routing_mode == "hard":
            compressed = folded.new_zeros(
                folded.shape[0],
                folded.shape[1],
                folded.shape[2],
                self.out_channels,
            )
            for expert_idx, expert in enumerate(self.experts):
                selected = selected_indices == expert_idx
                if not selected.any():
                    continue
                expert_output = expert(folded[selected])
                expert_output = self.expert_post_convs[expert_idx](expert_output)
                expert_weight = gate_weights[selected, expert_idx].to(
                    dtype=expert_output.dtype
                ).view(-1, 1, 1, 1)
                compressed[selected] = (expert_output * expert_weight).to(
                    dtype=compressed.dtype
                )
        else:
            expert_outputs = torch.stack(
                [
                    post_conv(expert(folded))
                    for expert, post_conv in zip(self.experts, self.expert_post_convs)
                ],
                dim=-1,
            )
            compressed = (
                expert_outputs * gate_weights[:, None, None, None, :]
            ).sum(dim=-1)
        residual = F.avg_pool2d(
            x,
            kernel_size=self.stride,
            stride=self.stride,
        )
        residual = residual.permute(0, 2, 3, 1).contiguous()
        output = compressed + self.skip(residual)

        usage = gate_weights.mean(dim=0)
        target = torch.full_like(usage, 1.0 / float(len(self.expert_names)))
        balance_loss = F.mse_loss(usage.float(), target.float())
        logit_l2_loss = gate_logits.float().pow(2).mean()
        aux_loss = (
            self.balance_loss_weight * balance_loss
            + self.logit_l2_weight * logit_l2_loss
        )
        stats = {
            "uses_phase_fold_cmr": 1.0,
            "uses_external_compression_logits": float(external_logits is not None),
            "uses_compression_channel_gate": float(channel_gate is not None),
            "uses_hard_cmr_routing": float(self.routing_mode == "hard"),
            "uses_feature_stats": float(self.use_feature_stats),
            "warmup_active": float(warmup_active),
            "warmup_steps": float(self.warmup_steps),
            "routing_updates": self.routing_updates.detach().float(),
            "temperature": float(self.temperature),
            "balance_loss": balance_loss.detach(),
            "logit_l2_loss": logit_l2_loss.detach(),
            "aux_loss": aux_loss.detach(),
            "gate_entropy": (
                -(gate_weights.float() * gate_weights.float().clamp_min(1e-8).log())
                .sum(dim=-1)
                .mean()
                .detach()
            ),
            "gate_max_weight": gate_weights.max(dim=-1).values.mean().detach(),
            "_cmr_aux_loss_tensor": aux_loss,
        }
        for idx, name in enumerate(self.expert_names):
            stats[f"{name}_weight"] = usage[idx].detach()
            stats[f"{name}_probability"] = gate_probabilities[:, idx].mean().detach()
            stats[f"{name}_selected"] = selected_mask[:, idx].float().mean().detach()
            stats[f"{name}_hidden_multiplier"] = float(self.hidden_multipliers[idx])
            stats[f"{name}_conv_depth"] = float(self.expert_conv_depths[idx])
        if return_stats:
            return output, stats
        return output

class ConvResidualBlock2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels=None,
        conv_type="standard",
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.use_fused_groupnorm_gelu = False
        out_channels = in_channels if out_channels is None else out_channels
        self.norm1 = nn.GroupNorm(1, in_channels, eps=1e-6).to(device).to(dtype)
        self.conv1 = make_spatial_conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            conv_type=conv_type,
            device=device,
            dtype=dtype,
        )
        self.norm2 = nn.GroupNorm(1, out_channels, eps=1e-6).to(device).to(dtype)
        self.conv2 = make_spatial_conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            conv_type=conv_type,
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
        residual = self.skip(x)
        x = self.conv1(
            fused_group_norm_gelu(
                x,
                self.norm1,
                enabled=self.use_fused_groupnorm_gelu,
            )
        )
        x = self.conv2(
            fused_group_norm_gelu(
                x,
                self.norm2,
                enabled=self.use_fused_groupnorm_gelu,
            )
        )
        return x + residual

class MapConvResidualStack(nn.Module):
    def __init__(self, dim, depth, device, dtype, conv_type="standard"):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                ConvResidualBlock2d(
                    dim,
                    dim,
                    conv_type=conv_type,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, stage_map):
        if len(self.blocks) == 0:
            return stage_map
        x = stage_map.permute(0, 3, 1, 2).contiguous()
        for block in self.blocks:
            x = block(x)
        return x.permute(0, 2, 3, 1).contiguous()

class SpatialFusionBlock(nn.Module):
    def __init__(
        self,
        low_dim,
        skip_dim,
        out_dim,
        refinement_depth,
        device,
        dtype,
    ):
        super().__init__()
        self.use_fused_groupnorm_gelu = False
        self.input_norm = nn.GroupNorm(1, low_dim + skip_dim, eps=1e-6).to(device).to(dtype)
        self.input_conv = nn.Conv2d(
            low_dim + skip_dim,
            out_dim,
            kernel_size=3,
            padding=1,
            device=device,
            dtype=dtype,
        )
        self.skip = (
            nn.Identity()
            if low_dim == out_dim
            else nn.Conv2d(
                low_dim,
                out_dim,
                kernel_size=1,
                device=device,
                dtype=dtype,
            )
        )
        self.refinement = nn.ModuleList(
            [
                ConvResidualBlock2d(
                    out_dim,
                    out_dim,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(refinement_depth)
            ]
        )

    def forward(self, low_map, skip_map):
        low = low_map.permute(0, 3, 1, 2).contiguous()
        skip = skip_map.permute(0, 3, 1, 2).contiguous()
        fused = self.input_conv(
            fused_group_norm_gelu(
                torch.cat([low, skip], dim=1),
                self.input_norm,
                enabled=self.use_fused_groupnorm_gelu,
            )
        )
        fused = fused + self.skip(low)
        for block in self.refinement:
            fused = block(fused)
        return fused.permute(0, 2, 3, 1).contiguous()

class MapPredictionHead(nn.Module):
    def __init__(
        self,
        hidden_size,
        patch_size,
        out_channels,
        prediction_head_type,
        conv_block_depth,
        conv_type,
        device,
        dtype,
    ):
        super().__init__()
        self.use_fused_groupnorm_gelu = False
        self.patch_size = patch_size
        self.out_channels = out_channels
        self.patch_dim = patch_size * patch_size * out_channels
        self.prediction_head_type = prediction_head_type
        self.norm = nn.LayerNorm(
            hidden_size,
            elementwise_affine=False,
            eps=1e-6,
            device=device,
            dtype=dtype,
        )
        self.use_conv_head = prediction_head_type == "anchor_conv_upsample"
        if self.use_conv_head:
            self.stem = make_spatial_conv2d(
                hidden_size,
                hidden_size,
                kernel_size=3,
                padding=1,
                conv_type=conv_type,
                device=device,
                dtype=dtype,
            )
            self.blocks = nn.ModuleList(
                [
                    ConvResidualBlock2d(
                        hidden_size,
                        hidden_size,
                        conv_type=conv_type,
                        device=device,
                        dtype=dtype,
                    )
                    for _ in range(conv_block_depth)
                ]
            )
            self.out_norm = nn.GroupNorm(1, hidden_size, eps=1e-6).to(device).to(dtype)
            self.out_conv = nn.Conv2d(
                hidden_size,
                self.patch_dim,
                kernel_size=3,
                padding=1,
                device=device,
                dtype=dtype,
            )
        else:
            self.linear = nn.Linear(
                hidden_size,
                self.patch_dim,
                device=device,
                dtype=dtype,
            )

    def forward(self, context_map):
        normalized = self.norm(context_map)
        if not self.use_conv_head:
            tokens = map_to_tokens(normalized)
            return self.linear(tokens)

        x = normalized.permute(0, 3, 1, 2).contiguous()
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        x = self.out_conv(
            fused_group_norm_gelu(
                x,
                self.out_norm,
                enabled=self.use_fused_groupnorm_gelu,
            )
        )
        return map_to_tokens(x.permute(0, 2, 3, 1).contiguous())

class ChildOffsetPositionalEmbedding(nn.Module):
    """Repeat a learned 2x2 offset code after each x2 upsample."""

    def __init__(self, dim, device, dtype):
        super().__init__()
        self.pos_embed = nn.Parameter(
            torch.zeros(1, 2, 2, dim, device=device, dtype=dtype)
        )
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, stage_map):
        _, h, w, _ = stage_map.shape
        if h % 2 != 0 or w % 2 != 0:
            raise ValueError(
                "ChildOffsetPositionalEmbedding requires even spatial dimensions, "
                f"got {(h, w)}"
            )
        return stage_map + self.pos_embed.repeat(1, h // 2, w // 2, 1)

class StageContentAwareChannelGate(nn.Module):
    """Predict a per-channel gate residual from the decoder context and skip summary."""

    def __init__(self, decoder_dim, condition_dim, device, dtype):
        super().__init__()
        hidden_dim = max(decoder_dim, condition_dim)
        self.condition_norm = nn.LayerNorm(condition_dim, eps=1e-6, device=device, dtype=dtype)
        self.low_norm = nn.LayerNorm(decoder_dim, eps=1e-6, device=device, dtype=dtype)
        self.skip_norm = nn.LayerNorm(decoder_dim, eps=1e-6, device=device, dtype=dtype)
        self.input_proj = nn.Linear(
            condition_dim + decoder_dim * 2,
            hidden_dim,
            device=device,
            dtype=dtype,
        )
        self.output_proj = nn.Linear(
            hidden_dim,
            decoder_dim,
            device=device,
            dtype=dtype,
        )
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, condition, low_map, skip_map):
        low_summary = self.low_norm(low_map.mean(dim=(1, 2)))
        skip_summary = self.skip_norm(skip_map.mean(dim=(1, 2)))
        condition_summary = self.condition_norm(condition)
        hidden = F.gelu(
            self.input_proj(
                torch.cat([condition_summary, low_summary, skip_summary], dim=-1)
            )
        )
        return self.output_proj(hidden).view(condition.shape[0], 1, 1, -1)

class StageContentAwareSpatialGate(nn.Module):
    """Predict a per-location gate residual from local decoder/skip features."""

    def __init__(self, decoder_dim, condition_dim, device, dtype):
        super().__init__()
        self.condition_norm = nn.LayerNorm(condition_dim, eps=1e-6, device=device, dtype=dtype)
        self.low_norm = nn.LayerNorm(decoder_dim, eps=1e-6, device=device, dtype=dtype)
        self.skip_norm = nn.LayerNorm(decoder_dim, eps=1e-6, device=device, dtype=dtype)
        self.condition_proj = nn.Linear(
            condition_dim,
            decoder_dim,
            device=device,
            dtype=dtype,
        )
        self.input_norm = nn.GroupNorm(1, decoder_dim * 3, eps=1e-6).to(device).to(dtype)
        self.input_conv = nn.Conv2d(
            decoder_dim * 3,
            decoder_dim,
            kernel_size=3,
            padding=1,
            device=device,
            dtype=dtype,
        )
        self.hidden_norm = nn.GroupNorm(1, decoder_dim, eps=1e-6).to(device).to(dtype)
        self.hidden_conv = nn.Conv2d(
            decoder_dim,
            decoder_dim,
            kernel_size=3,
            padding=1,
            device=device,
            dtype=dtype,
        )
        self.output_conv = nn.Conv2d(
            decoder_dim,
            1,
            kernel_size=1,
            device=device,
            dtype=dtype,
        )
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)

    def forward(self, condition, low_map, skip_map):
        batch_size, height, width, _ = low_map.shape
        low = self.low_norm(low_map).permute(0, 3, 1, 2).contiguous()
        skip = self.skip_norm(skip_map).permute(0, 3, 1, 2).contiguous()
        condition_map = self.condition_proj(self.condition_norm(condition)).view(
            batch_size, -1, 1, 1
        )
        condition_map = condition_map.expand(-1, -1, height, width)
        hidden = torch.cat([low, skip, condition_map], dim=1)
        hidden = self.input_conv(F.gelu(self.input_norm(hidden)))
        hidden = self.hidden_conv(F.gelu(self.hidden_norm(hidden)))
        return self.output_conv(hidden).permute(0, 2, 3, 1).contiguous()

class FinalSkipRefiner(nn.Module):
    """Re-inject the highest-resolution encoder skip before the prediction head."""

    def __init__(
        self,
        resolution,
        decoder_dim,
        skip_dim,
        condition_dim,
        refinement_depth,
        refinement_conv_type,
        use_channel_gate,
        use_spatial_gate,
        device,
        dtype,
    ):
        super().__init__()
        self.resolution = resolution
        self.decoder_dim = decoder_dim
        self.skip_proj = (
            nn.Identity()
            if skip_dim == decoder_dim
            else nn.Linear(skip_dim, decoder_dim, device=device, dtype=dtype)
        )
        self.gate = StageTimestepGate(condition_dim, device, dtype)
        self.channel_gate = (
            StageContentAwareChannelGate(decoder_dim, condition_dim, device, dtype)
            if use_channel_gate
            else None
        )
        self.spatial_gate = (
            StageContentAwareSpatialGate(decoder_dim, condition_dim, device, dtype)
            if use_spatial_gate
            else None
        )
        self.local_fusion = SpatialFusionBlock(
            low_dim=decoder_dim,
            skip_dim=decoder_dim,
            out_dim=decoder_dim,
            refinement_depth=0,
            device=device,
            dtype=dtype,
        )
        self.refinement = MapConvResidualStack(
            decoder_dim,
            depth=refinement_depth,
            device=device,
            dtype=dtype,
            conv_type=refinement_conv_type,
        )

    def forward(
        self,
        final_map,
        skip_map,
        condition,
        disable_skip=False,
        force_skip_gate_value=None,
        gate_floor=None,
        stage_router_weight=None,
    ):
        stage_stats = {
            "resolution": int(self.resolution),
            "decoder_dim": int(self.decoder_dim),
            "skip_used": float(skip_map is not None),
            "uses_content_channel_gate": float(self.channel_gate is not None),
            "uses_spatial_gate": float(self.spatial_gate is not None),
        }
        if skip_map is None:
            refined = self.refinement(final_map)
            stage_stats["output_norm"] = refined.norm(dim=-1).mean().detach()
            return refined, stage_stats

        skip = self.skip_proj(skip_map)
        raw_gate = self.gate.compute_gate(condition, skip.shape[0])
        gate_logits = torch.logit(raw_gate.clamp(1e-6, 1.0 - 1e-6))
        gate = raw_gate
        if self.spatial_gate is not None:
            spatial_gate_delta = self.spatial_gate(condition, final_map, skip)
            gate_logits = gate_logits + spatial_gate_delta
            stage_stats["spatial_gate_delta_norm"] = spatial_gate_delta.norm(dim=-1).mean().detach()
        if self.channel_gate is not None:
            channel_gate_delta = self.channel_gate(condition, final_map, skip)
            gate_logits = gate_logits + channel_gate_delta
            stage_stats["channel_gate_delta_norm"] = channel_gate_delta.norm(dim=-1).mean().detach()
        if self.spatial_gate is not None or self.channel_gate is not None:
            gate = torch.sigmoid(gate_logits)
        if disable_skip:
            gate = torch.zeros_like(gate)
        if force_skip_gate_value is not None:
            gate = torch.full_like(gate, float(force_skip_gate_value))
        if gate_floor is not None:
            gate = gate_floor + (1.0 - gate_floor) * gate
        if stage_router_weight is not None:
            gate = gate * stage_router_weight
            stage_stats["stage_router_weight"] = stage_router_weight.mean().detach()

        gated_skip = skip * gate
        refined = self.local_fusion(final_map, gated_skip)
        refined = self.refinement(refined)
        stage_stats["raw_gate_mean"] = raw_gate.mean().detach()
        stage_stats["raw_gate_std"] = raw_gate.std(unbiased=False).detach()
        stage_stats["gate_mean"] = gate.mean().detach()
        stage_stats["gate_std"] = gate.std(unbiased=False).detach()
        stage_stats["skip_norm"] = gated_skip.norm(dim=-1).mean().detach()
        stage_stats["output_norm"] = refined.norm(dim=-1).mean().detach()
        return refined, stage_stats

class Aux4x4DecoderContextAdapter(nn.Module):
    """Turn a coarse 4x4 bottleneck summary into a gated decoder-anchor residual."""

    def __init__(
        self,
        context_dim,
        target_dim,
        context_resolution,
        target_resolution,
        condition_dim,
        prepool_depth,
        context_depth,
        fusion_depth,
        conv_type,
        upsample_mode,
        use_timestep_gate,
        residual_scale_multiplier,
        device,
        dtype,
    ):
        super().__init__()
        self.context_resolution = int(context_resolution)
        self.target_resolution = int(target_resolution)
        self.target_dim = int(target_dim)
        self.upsample_mode = upsample_mode
        self.use_timestep_gate = bool(use_timestep_gate)
        self.residual_scale_multiplier = float(residual_scale_multiplier)

        self.prepool_refine = MapConvResidualStack(
            context_dim,
            depth=prepool_depth,
            device=device,
            dtype=dtype,
            conv_type=conv_type,
        )
        self.context_norm = nn.LayerNorm(
            context_dim, eps=1e-6, device=device, dtype=dtype
        )
        self.context_proj = nn.Linear(
            context_dim, target_dim, device=device, dtype=dtype
        )
        self.context_pos_embed = AnchorPositionalEmbedding(
            self.context_resolution, target_dim, device, dtype
        )
        self.context_refine = MapConvResidualStack(
            target_dim,
            depth=context_depth,
            device=device,
            dtype=dtype,
            conv_type=conv_type,
        )
        self.target_norm = nn.LayerNorm(
            target_dim, eps=1e-6, device=device, dtype=dtype
        )
        self.fusion_norm = nn.GroupNorm(1, target_dim * 2, eps=1e-6).to(device).to(dtype)
        self.fusion_conv = make_spatial_conv2d(
            target_dim * 2,
            target_dim,
            kernel_size=3,
            padding=1,
            conv_type=conv_type,
            device=device,
            dtype=dtype,
        )
        self.fusion_refine = MapConvResidualStack(
            target_dim,
            depth=fusion_depth,
            device=device,
            dtype=dtype,
            conv_type=conv_type,
        )
        self.out_norm = nn.GroupNorm(1, target_dim, eps=1e-6).to(device).to(dtype)
        self.out_conv = make_spatial_conv2d(
            target_dim,
            target_dim,
            kernel_size=1,
            padding=0,
            conv_type=conv_type,
            device=device,
            dtype=dtype,
        )
        self.timestep_gate = (
            StageTimestepGate(condition_dim, device, dtype)
            if self.use_timestep_gate
            else None
        )
        self.residual_scale = nn.Parameter(
            torch.zeros(1, 1, 1, target_dim, device=device, dtype=dtype)
        )

    def _resize_cf(self, x, size):
        if x.shape[-2:] == size:
            return x
        kwargs = {}
        if self.upsample_mode in {"bilinear", "bicubic"}:
            kwargs["align_corners"] = False
        return F.interpolate(x, size=size, mode=self.upsample_mode, **kwargs)

    def _make_context_4x4(self, context_map):
        context_map = self.prepool_refine(context_map)
        context_cf = context_map.permute(0, 3, 1, 2).contiguous()
        if context_cf.shape[-2:] != (
            self.context_resolution,
            self.context_resolution,
        ):
            context_cf = F.adaptive_avg_pool2d(
                context_cf,
                (self.context_resolution, self.context_resolution),
            )
        return context_cf.permute(0, 2, 3, 1).contiguous()

    def forward(self, context_map, target_map, condition):
        context_4x4 = self._make_context_4x4(context_map)
        context = self.context_proj(self.context_norm(context_4x4))
        context = self.context_pos_embed(context)
        context = self.context_refine(context)

        context_cf = context.permute(0, 3, 1, 2).contiguous()
        context_cf = self._resize_cf(context_cf, target_map.shape[1:3])
        target_cf = self.target_norm(target_map).permute(0, 3, 1, 2).contiguous()
        fused = torch.cat([target_cf, context_cf], dim=1)
        delta_cf = self.fusion_conv(F.gelu(self.fusion_norm(fused)))
        delta = delta_cf.permute(0, 2, 3, 1).contiguous()
        delta = self.fusion_refine(delta)
        delta_cf = delta.permute(0, 3, 1, 2).contiguous()
        delta_cf = self.out_conv(F.gelu(self.out_norm(delta_cf)))
        delta = delta_cf.permute(0, 2, 3, 1).contiguous()

        raw_gate = None
        gate = self.residual_scale
        if self.timestep_gate is not None:
            raw_gate = self.timestep_gate.compute_gate(condition, target_map.shape[0])
            gate = gate * raw_gate
        effective_gate = self.residual_scale_multiplier * gate
        output = target_map + effective_gate * delta
        stats = {
            "context_norm": context_4x4.norm(dim=-1).mean().detach(),
            "projected_context_norm": context.norm(dim=-1).mean().detach(),
            "upsampled_context_norm": context_cf.norm(dim=1).mean().detach(),
            "delta_norm": delta.norm(dim=-1).mean().detach(),
            "residual_scale_abs_mean": self.residual_scale.abs().mean().detach(),
            "residual_scale_abs_max": self.residual_scale.abs().max().detach(),
            "effective_gate_abs_mean": effective_gate.abs().mean().detach(),
            "residual_scale_multiplier": float(self.residual_scale_multiplier),
            "output_norm": output.norm(dim=-1).mean().detach(),
        }
        if raw_gate is not None:
            stats["timestep_gate_mean"] = raw_gate.mean().detach()
            stats["timestep_gate_std"] = raw_gate.std(unbiased=False).detach()
        return output, stats

class DecoderFusionStage(nn.Module):
    def __init__(
        self,
        resolution,
        input_dim,
        output_dim,
        skip_dim,
        stage_depth,
        fusion_conv_depth,
        pre_conv_depth,
        post_conv_depth,
        fusion_mode,
        gate_type,
        use_channel_gate,
        use_spatial_gate,
        pos_embed_type,
        condition_dim,
        text_dim,
        has_text,
        ssm_cfg,
        norm_epsilon,
        rms_norm,
        residual_in_fp32,
        fused_add_norm,
        scan_type,
        processor_scan_type,
        processor_window_size,
        processor_shift_size,
        use_mamba_size_router,
        mamba_size_presets,
        mamba_size_router_top_k,
        mamba_size_router_weight_mode,
        use_jit,
        use_checkpoint,
        device,
        dtype,
    ):
        super().__init__()
        self.resolution = resolution
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.fusion_mode = fusion_mode
        self.gate_type = gate_type
        self.pos_embed_type = pos_embed_type
        self.use_channel_gate = use_channel_gate
        self.use_spatial_gate = use_spatial_gate
        self.text_dim = int(condition_dim if text_dim is None else text_dim)
        self.processor_scan_type = processor_scan_type
        self.processor_window_size = int(processor_window_size)
        self.processor_shift_size = int(processor_shift_size)
        self.upsample = ConvUpsampleBlock(
            input_dim,
            output_dim,
            upsample=True,
            device=device,
            dtype=dtype,
        )
        self.skip_proj = (
            nn.Identity()
            if skip_dim == output_dim
            else nn.Linear(skip_dim, output_dim, device=device, dtype=dtype)
        )
        if fusion_mode == "concat":
            self.local_fusion = SpatialFusionBlock(
                low_dim=output_dim,
                skip_dim=output_dim,
                out_dim=output_dim,
                refinement_depth=fusion_conv_depth,
                device=device,
                dtype=dtype,
            )
            self.gated_sum_refinement = None
        elif fusion_mode == "gated_sum":
            self.local_fusion = None
            self.gated_sum_refinement = MapConvResidualStack(
                output_dim,
                depth=max(1, fusion_conv_depth),
                device=device,
                dtype=dtype,
            )
        else:
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")

        if gate_type != "stage_timestep":
            raise ValueError(f"Unsupported fusion_gate_type: {gate_type}")
        if pos_embed_type not in {"anchor_shared", "none"}:
            raise ValueError(f"Unsupported fusion_pos_embed_type: {pos_embed_type}")
        self.gate = StageTimestepGate(condition_dim, device, dtype)
        self.channel_gate = (
            StageContentAwareChannelGate(output_dim, condition_dim, device, dtype)
            if use_channel_gate
            else None
        )
        self.spatial_gate = (
            StageContentAwareSpatialGate(output_dim, condition_dim, device, dtype)
            if use_spatial_gate
            else None
        )
        self.condition_proj = (
            nn.Identity()
            if condition_dim == output_dim
            else nn.Linear(condition_dim, output_dim, device=device, dtype=dtype)
        )
        self.uses_decoder_text_proj = bool(has_text and self.text_dim != output_dim)
        self.text_proj = (
            None
            if not has_text
            else (
                nn.Linear(self.text_dim, output_dim, device=device, dtype=dtype)
                if self.uses_decoder_text_proj
                else nn.Identity()
            )
        )
        self.absolute_pos_embed = (
            AnchorPositionalEmbedding(resolution, output_dim, device, dtype)
            if pos_embed_type == "anchor_shared"
            else None
        )
        self.child_pos_embed = (
            ChildOffsetPositionalEmbedding(output_dim, device, dtype)
            if pos_embed_type == "anchor_shared"
            else None
        )
        self.low_only_refinement = MapConvResidualStack(
            output_dim,
            depth=max(1, fusion_conv_depth),
            device=device,
            dtype=dtype,
        )
        self.pre_mamba_blocks = MapConvResidualStack(
            output_dim,
            depth=pre_conv_depth,
            device=device,
            dtype=dtype,
        )
        if use_mamba_size_router:
            self.processor = RoutedMambaSizeProcessor(
                dim=output_dim,
                resolution=resolution,
                preset_specs=mamba_size_presets,
                has_text=has_text,
                ssm_cfg=ssm_cfg,
                norm_epsilon=norm_epsilon,
                rms_norm=rms_norm,
                residual_in_fp32=residual_in_fp32,
                fused_add_norm=fused_add_norm,
                drop_path_rate=0.0,
                scan_type=scan_type,
                processor_scan_type=self.processor_scan_type,
                processor_window_size=self.processor_window_size,
                processor_shift_size=self.processor_shift_size,
                router_top_k=mamba_size_router_top_k,
                router_weight_mode=mamba_size_router_weight_mode,
                use_jit=use_jit,
                use_checkpoint=use_checkpoint,
                device=device,
                dtype=dtype,
            )
        else:
            dpr = torch.linspace(0, 0.0, stage_depth).tolist()
            processor_cls = (
                MapWindowMambaResidualProcessor
                if self.processor_window_size > 0
                else MapMambaResidualProcessor
            )
            processor_kwargs = dict(
                dim=output_dim,
                depth=stage_depth,
                resolution=resolution,
                has_text=has_text,
                ssm_cfg=ssm_cfg,
                norm_epsilon=norm_epsilon,
                rms_norm=rms_norm,
                residual_in_fp32=residual_in_fp32,
                fused_add_norm=fused_add_norm,
                drop_path_values=dpr,
                scan_type=self.processor_scan_type,
                use_jit=use_jit,
                use_checkpoint=use_checkpoint,
                device=device,
                dtype=dtype,
            )
            if processor_cls is MapWindowMambaResidualProcessor:
                processor_kwargs.update(
                    window_size=self.processor_window_size,
                    shift_size=self.processor_shift_size,
                )
            self.processor = processor_cls(**processor_kwargs)
        self.post_mamba_blocks = MapConvResidualStack(
            output_dim,
            depth=post_conv_depth,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        low_map,
        skip_map,
        condition,
        text=None,
        disable_stage=False,
        force_stage_gate_value=None,
        gate_floor=None,
        stage_router_weight=None,
    ):
        low = low_map.permute(0, 3, 1, 2).contiguous()
        low = self.upsample(low).permute(0, 2, 3, 1).contiguous()
        if low.shape[1:3] != (self.resolution, self.resolution):
            low_cf = low.permute(0, 3, 1, 2).contiguous()
            low_cf = F.interpolate(
                low_cf,
                size=(self.resolution, self.resolution),
                mode="nearest",
            )
            low = low_cf.permute(0, 2, 3, 1).contiguous()
        if self.child_pos_embed is not None:
            low = self.child_pos_embed(low)

        collect_runtime_stats = bool(getattr(self, "collect_runtime_stats", True))
        stage_stats = (
            {
                "resolution": int(self.resolution),
                "input_dim": int(self.input_dim),
                "output_dim": int(self.output_dim),
                "skip_used": float(skip_map is not None),
                "uses_stage_pos_embed": float(self.absolute_pos_embed is not None),
                "uses_child_pos_embed": float(self.child_pos_embed is not None),
                "uses_content_channel_gate": float(self.channel_gate is not None),
                "uses_spatial_gate": float(self.spatial_gate is not None),
                "uses_local_window_mamba": float(self.processor_window_size > 0),
                "uses_decoder_text_proj": float(self.uses_decoder_text_proj),
            }
            if collect_runtime_stats
            else {}
        )
        processor_condition = self.condition_proj(condition)
        if collect_runtime_stats and text is not None:
            stage_stats["decoder_text_input_dim"] = int(text.shape[-1])
        processor_text = (
            self.text_proj(text)
            if text is not None and self.text_proj is not None
            else text
        )
        if collect_runtime_stats and processor_text is not None:
            stage_stats["decoder_text_dim"] = int(processor_text.shape[-1])
        if skip_map is None:
            if self.absolute_pos_embed is not None:
                low = self.absolute_pos_embed(low)
            low = self.low_only_refinement(low)
            low = self.pre_mamba_blocks(low)
            refined, block_stats = self.processor(
                low, processor_condition, text=processor_text
            )
            refined = self.post_mamba_blocks(refined)
            stage_stats.update(block_stats)
            return refined, stage_stats

        skip = self.skip_proj(skip_map)
        raw_gate = self.gate.compute_gate(condition, skip.shape[0])
        gate_logits = torch.logit(raw_gate.clamp(1e-6, 1.0 - 1e-6))
        gate = raw_gate
        if self.spatial_gate is not None:
            spatial_gate_delta = self.spatial_gate(condition, low, skip)
            gate_logits = gate_logits + spatial_gate_delta
            if collect_runtime_stats:
                stage_stats["spatial_gate_delta_norm"] = spatial_gate_delta.norm(dim=-1).mean().detach()
        if self.channel_gate is not None:
            channel_gate_delta = self.channel_gate(condition, low, skip)
            gate_logits = gate_logits + channel_gate_delta
            if collect_runtime_stats:
                stage_stats["channel_gate_delta_norm"] = channel_gate_delta.norm(dim=-1).mean().detach()
        if self.spatial_gate is not None or self.channel_gate is not None:
            gate = torch.sigmoid(gate_logits)
        if disable_stage:
            gate = torch.zeros_like(gate)
        if force_stage_gate_value is not None:
            gate = torch.full_like(gate, float(force_stage_gate_value))
        if gate_floor is not None:
            gate = gate_floor + (1.0 - gate_floor) * gate
        if stage_router_weight is not None:
            gate = gate * stage_router_weight
            if collect_runtime_stats:
                stage_stats["stage_router_weight"] = stage_router_weight.mean().detach()

        gated_skip = skip * gate
        if self.fusion_mode == "concat":
            fused = self.local_fusion(low, gated_skip)
        else:
            fused = low + gated_skip
            fused = self.gated_sum_refinement(fused)
        if self.absolute_pos_embed is not None:
            fused = self.absolute_pos_embed(fused)
        fused = self.pre_mamba_blocks(fused)

        refined, block_stats = self.processor(
            fused, processor_condition, text=processor_text
        )
        refined = self.post_mamba_blocks(refined)
        if not collect_runtime_stats:
            return refined, stage_stats
        stage_stats.update(block_stats)
        stage_stats["raw_gate_mean"] = raw_gate.mean().detach()
        stage_stats["raw_gate_std"] = raw_gate.std(unbiased=False).detach()
        stage_stats["gate_mean"] = gate.mean().detach()
        stage_stats["gate_std"] = gate.std(unbiased=False).detach()
        stage_stats["skip_norm"] = gated_skip.norm(dim=-1).mean().detach()
        return refined, stage_stats

    def forward_from_skip(
        self,
        skip_map,
        condition,
        text=None,
        disable_stage=False,
        force_stage_gate_value=None,
        gate_floor=None,
        stage_router_weight=None,
    ):
        collect_runtime_stats = bool(getattr(self, "collect_runtime_stats", True))
        stage_stats = (
            {
                "resolution": int(self.resolution),
                "input_dim": int(self.output_dim),
                "output_dim": int(self.output_dim),
                "skip_used": 1.0,
                "started_from_bottleneck_skip": 1.0,
                "uses_stage_pos_embed": float(self.absolute_pos_embed is not None),
                "uses_child_pos_embed": 0.0,
                "uses_content_channel_gate": float(self.channel_gate is not None),
                "uses_spatial_gate": float(self.spatial_gate is not None),
                "uses_local_window_mamba": float(self.processor_window_size > 0),
                "uses_decoder_text_proj": float(self.uses_decoder_text_proj),
            }
            if collect_runtime_stats
            else {}
        )
        processor_condition = self.condition_proj(condition)
        if collect_runtime_stats and text is not None:
            stage_stats["decoder_text_input_dim"] = int(text.shape[-1])
        processor_text = (
            self.text_proj(text)
            if text is not None and self.text_proj is not None
            else text
        )
        if collect_runtime_stats and processor_text is not None:
            stage_stats["decoder_text_dim"] = int(processor_text.shape[-1])

        skip = self.skip_proj(skip_map)
        raw_gate = self.gate.compute_gate(condition, skip.shape[0])
        gate_logits = torch.logit(raw_gate.clamp(1e-6, 1.0 - 1e-6))
        gate = raw_gate
        if self.spatial_gate is not None:
            spatial_gate_delta = self.spatial_gate(condition, skip, skip)
            gate_logits = gate_logits + spatial_gate_delta
            if collect_runtime_stats:
                stage_stats["spatial_gate_delta_norm"] = (
                    spatial_gate_delta.norm(dim=-1).mean().detach()
                )
        if self.channel_gate is not None:
            channel_gate_delta = self.channel_gate(condition, skip, skip)
            gate_logits = gate_logits + channel_gate_delta
            if collect_runtime_stats:
                stage_stats["channel_gate_delta_norm"] = (
                    channel_gate_delta.norm(dim=-1).mean().detach()
                )
        if self.spatial_gate is not None or self.channel_gate is not None:
            gate = torch.sigmoid(gate_logits)
        if disable_stage:
            gate = torch.zeros_like(gate)
        if force_stage_gate_value is not None:
            gate = torch.full_like(gate, float(force_stage_gate_value))
        if gate_floor is not None:
            gate = gate_floor + (1.0 - gate_floor) * gate
        if stage_router_weight is not None:
            gate = gate * stage_router_weight
            if collect_runtime_stats:
                stage_stats["stage_router_weight"] = stage_router_weight.mean().detach()

        started = skip * gate
        if self.absolute_pos_embed is not None:
            started = self.absolute_pos_embed(started)
        started = self.pre_mamba_blocks(started)
        refined, block_stats = self.processor(
            started, processor_condition, text=processor_text
        )
        refined = self.post_mamba_blocks(refined)
        if not collect_runtime_stats:
            return refined, stage_stats
        stage_stats.update(block_stats)
        stage_stats["raw_gate_mean"] = raw_gate.mean().detach()
        stage_stats["raw_gate_std"] = raw_gate.std(unbiased=False).detach()
        stage_stats["gate_mean"] = gate.mean().detach()
        stage_stats["gate_std"] = gate.std(unbiased=False).detach()
        stage_stats["skip_norm"] = started.norm(dim=-1).mean().detach()
        return refined, stage_stats

class HierarchicalMambaHybrid(nn.Module):
    def __init__(
        self,
        in_channels,
        embed_dim,
        img_dim,
        patch_size=1,
        out_channels=None,
        has_text=False,
        num_classes=-1,
        d_context=0,
        drop_path_rate=0.0,
        ssm_cfg=None,
        norm_epsilon=1e-5,
        rms_norm=True,
        fused_add_norm=True,
        residual_in_fp32=True,
        scan_type="v2",
        video_frames=0,
        tpe=False,
        device="cuda",
        use_pe=0,
        use_jit=True,
        use_checkpoint=False,
        dtype=torch.float32,
        hierarchy_window_size=2,
        hierarchy_stride=2,
        first_layer_stride=None,
        context_compress_type="mean",
        hierarchy_max_stages=None,
        hierarchy_stage_depth=2,
        hierarchy_allow_partial=True,
        share_stage_processor=False,
        hierarchical_output_mode="prediction",
        use_multiscale_fusion_head=True,
        fusion_mode="concat",
        fusion_selected_stages="32,16,8",
        fusion_anchor_resolution=4,
        decoder_anchor_resolution=None,
        fusion_stage_dim=256,
        fusion_stage_dim_overrides=None,
        fusion_gate_type="stage_timestep",
        fusion_pos_embed_type="anchor_shared",
        fusion_block_depth=1,
        fusion_stage_depth_overrides=None,
        fusion_channel_gate_stages=None,
        fusion_use_spatial_gate=False,
        fusion_conv_depth=0,
        fusion_pre_mamba_conv_depth=0,
        fusion_post_mamba_conv_depth=0,
        anchor_builder_depth=None,
        stage_scan_type_overrides=None,
        local_mamba_stage_resolutions="",
        local_mamba_window_size_overrides=None,
        local_mamba_shift_resolutions="",
        use_scan_type_router=False,
        scan_type_router_stages="auto",
        scan_type_router_experts="v2,zigzagN4,hilbertN4",
        scan_type_router_hidden_dim=None,
        scan_type_router_warmup_steps=20000,
        scan_type_router_transition_steps=0,
        scan_type_router_transition_top_k=1,
        scan_type_router_exploration_prob=0.1,
        scan_type_router_exploration_decay_steps=50000,
        scan_type_router_temperature=1.0,
        scan_type_router_usage_floor=0.05,
        scan_type_router_balance_loss_weight=0.0001,
        use_dsde_router=False,
        dsde_stages="16,8",
        dsde_num_blocks_8=2,
        dsde_num_blocks_16=2,
        dsde_num_blocks_32=0,
        dsde_gamma=0.5,
        dsde_stage_emb_dim=None,
        dsde_warmup_steps=30000,
        dsde_balance_loss_weight=0.0,
        dsde_random_experts=False,
        dsde_sparse_execute=True,
        use_dsde_v2_delta_modulation=False,
        dsde_v2_stages="16,8",
        dsde_v2_gamma=0.1,
        dsde_v2_warmup_steps=30000,
        dsde_v2_stage_emb_dim=None,
        use_dsde_v3_dynamics_router=False,
        dsde_v3_stages="16,8",
        dsde_v3_warmup_steps=30000,
        dsde_v3_warmup_mode="balanced",
        dsde_v3_stage_emb_dim=None,
        dsde_v3_balance_loss_weight=0.0,
        dsde_v3_delta_residual_gamma=0.03,
        dsde_v3_bc_residual_scale=0.05,
        dsde_v3_expert_delta_offsets="-0.05,0.0,0.05",
        dsde_v3_expert_b_scales="0.95,1.0,1.05",
        dsde_v3_expert_c_scales="1.05,1.0,0.95",
        dsde_v3_expert_names="semantic,base,detail",
        dsde_v3_stage_delta_offset_overrides=None,
        dsde_v3_stage_b_scale_overrides=None,
        dsde_v3_stage_c_scale_overrides=None,
        dsde_v3_stage_expert_name_overrides=None,
        use_dsde_v4_normalized_dynamics_router=False,
        dsde_v4_stages="16,8",
        dsde_v4_warmup_steps=30000,
        dsde_v4_warmup_mode="balanced",
        dsde_v4_stage_emb_dim=None,
        dsde_v4_balance_loss_weight=0.0,
        dsde_v4_max_delta=0.05,
        dsde_v4_max_bc_offset=0.05,
        dsde_v4_delta_scale_init=0.7,
        dsde_v4_bc_scale_init=1.0,
        dsde_v4_time_scale_strength=0.5,
        dsde_v4_load_bias_strength=0.0,
        dsde_v4_load_bias_ema=0.99,
        dsde_v4_expert_directions="-1,0,1",
        dsde_v4_expert_names="slow,base,fast",
        use_dsde_v5_centered_dynamics_router=False,
        dsde_v5_stages="16,8",
        dsde_v5_warmup_steps=30000,
        dsde_v5_warmup_mode="balanced",
        dsde_v5_stage_emb_dim=None,
        dsde_v5_balance_loss_weight=0.0,
        dsde_v5_max_delta_center=0.10,
        dsde_v5_max_delta_width=0.05,
        dsde_v5_max_bc_center=0.05,
        dsde_v5_max_bc_width=0.05,
        dsde_v5_width_scale_init=0.7,
        dsde_v5_time_scale_strength=0.5,
        dsde_v5_load_bias_strength=0.0,
        dsde_v5_load_bias_ema=0.99,
        dsde_v5_expert_anchors="-1,0,1",
        dsde_v5_expert_names="retain,base,update",
        use_integrated_scan_context_router_v1=False,
        use_integrated_scan_context_router_v2=False,
        integrated_scan_context_stages="auto",
        integrated_scan_context_hidden_dim=None,
        integrated_scan_context_stage_emb_dim=None,
        integrated_scan_context_context_mode="replace",
        integrated_scan_context_context_bias_scale=1.0,
        integrated_scan_context_context_warmup_steps=0,
        integrated_scan_context_stage_role_prior_strength=0.0,
        integrated_scan_context_alignment_loss_weight=0.0,
        integrated_scan_context_alignment_warmup_steps=0,
        fusion_prediction_head_type="anchor_conv_upsample",
        fusion_logging_verbose=True,
        highres_stage_depth=2,
        bottleneck_stage_depth=2,
        downsample_use_premix=False,
        downsample_premix_depth=0,
        downsample_conv_type="standard",
        highres_local_conv_depth=0,
        highres_local_conv_type="standard",
        prediction_head_conv_depth=0,
        prediction_head_conv_type="standard",
        final_skip_refiner_depth=0,
        final_skip_refiner_conv_type="standard",
        final_skip_refiner_use_channel_gate=True,
        final_skip_refiner_use_spatial_gate=True,
        use_aux_4x4_context=False,
        aux_4x4_inject_target="decoder_anchor",
        aux_4x4_context_resolution=4,
        aux_4x4_target_resolution=None,
        aux_4x4_prepool_depth=1,
        aux_4x4_context_depth=1,
        aux_4x4_fusion_depth=1,
        aux_4x4_conv_type="standard",
        aux_4x4_upsample_mode="bilinear",
        aux_4x4_use_timestep_gate=True,
        aux_4x4_residual_scale_multiplier=1.0,
        use_factorized_top4_router=False,
        routed_stage_resolutions="auto",
        routed_stage_count=4,
        include_anchor_in_stage_router=True,
        stage_router_top_k=4,
        stage_router_weight_floor=0.0,
        stage_router_max_weight=2.0,
        stage_router_weight_mode="selection",
        use_mamba_size_router=False,
        mamba_size_router_stages="auto",
        mamba_size_presets="small:1:0.75,base:2:1.0,large:4:1.25",
        encoder_mamba_size_presets=None,
        fusion_mamba_size_presets=None,
        encoder_mamba_size_preset_overrides=None,
        fusion_mamba_size_preset_overrides=None,
        mamba_size_router_top_k=1,
        mamba_size_router_weight_mode="selection",
        use_compression_router=False,
        compression_router_stages="auto",
        use_phase_fold_cmr=False,
        phase_fold_cmr_stages="auto",
        phase_fold_cmr_hidden_multipliers="1,2,4",
        phase_fold_cmr_routing_mode="hard",
        phase_fold_cmr_temperature=1.0,
        phase_fold_cmr_balance_loss_weight=0.001,
        phase_fold_cmr_logit_l2_weight=0.00001,
        phase_fold_cmr_expert_names=None,
        phase_fold_cmr_use_feature_stats=True,
        phase_fold_cmr_warmup_steps=0,
        phase_fold_cmr_expert_conv_depths=None,
        phase_fold_cmr_expert_conv_type="separable",
        use_integrated_router_controller=False,
        integrated_controller_stage_top_k=None,
        integrated_controller_hidden_dim=None,
        integrated_controller_use_channel_gate=False,
        integrated_controller_channel_gate_scale=0.1,
        integrated_controller_stage_select_mode="topk",
        integrated_controller_stage_select_threshold=0.5,
        integrated_controller_stage_select_threshold_margin=0.0,
        integrated_controller_stage_select_warmup_steps=0,
        integrated_controller_stage_select_warmup_min_selected=0,
        integrated_controller_stage_select_warmup_threshold_margin=0.0,
        integrated_controller_stage_min_selected=1,
        integrated_controller_stage_balance_mode="none",
        integrated_controller_stage_use_scale_prior_context=True,
        use_upfront_encoder_routing_plan=False,
        upfront_encoder_routing_cmr_to_edr_scale=0.0,
        use_dynamic_bottleneck=False,
        use_dynamic_bottleneck_batch1_fast_path=False,
        dynamic_bottleneck_candidate_stages="auto",
        use_encoder_mamba_depth_router=None,
        encoder_mamba_depth_router_stages="auto",
        encoder_mamba_depth_router_top_k=1,
        use_encoder_mamba_depth_router_v2=False,
        encoder_mamba_depth_router_v2_hidden_dim=128,
        encoder_mamba_depth_router_v2_channel_residual_scale=0.1,
        encoder_mamba_depth_router_v2_warmup_steps=10000,
        encoder_mamba_depth_router_v2_exploration_prob=0.1,
        encoder_mamba_depth_router_v2_exploration_decay_steps=50000,
        use_encoder_mamba_depth_router_v3=False,
        use_encoder_mamba_depth_router_v4=False,
        use_encoder_mamba_depth_router_prefix_efficient=False,
        encoder_mamba_depth_router_v4_balance_loss_weight=0.001,
        encoder_mamba_depth_router_v3_prior_alpha=1.5,
        encoder_mamba_depth_router_v3_prior_alpha_end=0.2,
        encoder_mamba_depth_router_v3_prior_decay_steps=100000,
        encoder_mamba_depth_router_v3_prior_temperature=0.35,
        encoder_mamba_depth_router_v3_logit_limit=4.0,
        encoder_mamba_depth_router_v3_route_loss_weight=0.001,
        encoder_mamba_depth_router_v3_depth_loss_weight=0.0005,
        encoder_mamba_depth_router_v3_logit_l2_weight=0.00001,
        ):
        super().__init__()
        self.factory_kwargs = {"device": device, "dtype": dtype}
        self.has_text = has_text
        self.ssm_cfg = ssm_cfg
        self.norm_epsilon = norm_epsilon
        self.rms_norm = rms_norm
        self.use_jit = use_jit
        self.in_channels = in_channels
        self.out_channels = out_channels if out_channels is not None else in_channels
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.drop_path_rate = drop_path_rate
        self.scan_type = scan_type
        self.use_pe = use_pe
        self.video_frames = video_frames
        self.tpe = tpe
        self.use_checkpoint = use_checkpoint
        self.fused_add_norm = fused_add_norm
        self.residual_in_fp32 = residual_in_fp32
        self.hierarchical_context = True
        self.hierarchy_window_size = hierarchy_window_size
        self.hierarchy_stride = hierarchy_stride
        self.first_layer_stride = (
            hierarchy_stride if first_layer_stride is None else first_layer_stride
        )
        self.context_compress_type = context_compress_type
        self.hierarchy_max_stages = hierarchy_max_stages
        self.hierarchy_stage_depth = hierarchy_stage_depth
        self.hierarchy_allow_partial = hierarchy_allow_partial
        self.hierarchical_output_mode = hierarchical_output_mode
        self.share_stage_processor = share_stage_processor
        self.use_multiscale_fusion_head = use_multiscale_fusion_head
        self.fusion_mode = fusion_mode
        self.fusion_selected_stages = parse_stage_resolution_spec(fusion_selected_stages)
        self.fusion_anchor_resolution = fusion_anchor_resolution
        self.bottleneck_resolution = fusion_anchor_resolution
        self.decoder_anchor_resolution = (
            fusion_anchor_resolution
            if decoder_anchor_resolution is None
            else int(decoder_anchor_resolution)
        )
        self.fusion_stage_dim = fusion_stage_dim
        self.fusion_stage_dim_overrides = parse_stage_override_spec(
            fusion_stage_dim_overrides, int
        )
        self.fusion_gate_type = fusion_gate_type
        self.fusion_pos_embed_type = fusion_pos_embed_type
        self.fusion_block_depth = fusion_block_depth
        self.fusion_stage_depth_overrides = parse_stage_override_spec(
            fusion_stage_depth_overrides, int
        )
        self.fusion_channel_gate_stages = {
            int(resolution)
            for resolution in parse_stage_resolution_spec(fusion_channel_gate_stages)
        }
        self.fusion_use_spatial_gate = bool(fusion_use_spatial_gate)
        self.fusion_conv_depth = int(fusion_conv_depth)
        self.fusion_pre_mamba_conv_depth = int(fusion_pre_mamba_conv_depth)
        self.fusion_post_mamba_conv_depth = int(fusion_post_mamba_conv_depth)
        self.anchor_builder_depth = (
            fusion_block_depth
            if anchor_builder_depth is None
            else int(anchor_builder_depth)
        )
        self.stage_scan_type_overrides = parse_stage_override_spec(
            stage_scan_type_overrides,
            lambda value: str(value).strip(),
        )
        self.local_mamba_stage_resolutions = set(
            parse_stage_resolution_spec(local_mamba_stage_resolutions)
        )
        self.local_mamba_window_size_overrides = parse_stage_override_spec(
            local_mamba_window_size_overrides, int
        )
        self.local_mamba_shift_resolutions = set(
            parse_stage_resolution_spec(local_mamba_shift_resolutions)
        )
        self.use_scan_type_router = parse_bool_value(use_scan_type_router)
        self.scan_type_router_stage_spec = scan_type_router_stages
        self.scan_type_router_stages = set()
        self.scan_type_router_experts = tuple(parse_csv_spec(scan_type_router_experts))
        scan_type_router_hidden_dim_spec = scan_type_router_hidden_dim
        self.scan_type_router_hidden_dim = (
            None
            if scan_type_router_hidden_dim_spec is None
            or (
                isinstance(scan_type_router_hidden_dim_spec, str)
                and scan_type_router_hidden_dim_spec.strip().lower()
                in {"", "auto", "none", "null"}
            )
            else int(scan_type_router_hidden_dim_spec)
        )
        self.scan_type_router_warmup_steps = int(scan_type_router_warmup_steps)
        self.scan_type_router_transition_steps = int(
            scan_type_router_transition_steps
        )
        self.scan_type_router_transition_top_k = int(
            scan_type_router_transition_top_k
        )
        self.scan_type_router_exploration_prob = float(
            scan_type_router_exploration_prob
        )
        self.scan_type_router_exploration_decay_steps = int(
            scan_type_router_exploration_decay_steps
        )
        self.scan_type_router_temperature = float(scan_type_router_temperature)
        self.scan_type_router_usage_floor = float(scan_type_router_usage_floor)
        self.scan_type_router_balance_loss_weight = float(
            scan_type_router_balance_loss_weight
        )
        self.use_dsde_router = parse_bool_value(use_dsde_router)
        self.dsde_stage_spec = dsde_stages
        self.dsde_stages = set()
        self.dsde_num_blocks_by_resolution = {
            8: int(dsde_num_blocks_8),
            16: int(dsde_num_blocks_16),
            32: int(dsde_num_blocks_32),
        }
        self.dsde_gamma = float(dsde_gamma)
        dsde_stage_emb_dim_spec = dsde_stage_emb_dim
        self.dsde_stage_emb_dim = (
            None
            if dsde_stage_emb_dim_spec is None
            or (
                isinstance(dsde_stage_emb_dim_spec, str)
                and dsde_stage_emb_dim_spec.strip().lower()
                in {"", "auto", "none", "null"}
            )
            else int(dsde_stage_emb_dim_spec)
        )
        self.dsde_warmup_steps = int(dsde_warmup_steps)
        self.dsde_balance_loss_weight = float(dsde_balance_loss_weight)
        self.dsde_random_experts = parse_bool_value(dsde_random_experts)
        self.dsde_sparse_execute = parse_bool_value(dsde_sparse_execute)
        self.use_dsde_v2_delta_modulation = parse_bool_value(
            use_dsde_v2_delta_modulation
        )
        self.dsde_v2_stage_spec = dsde_v2_stages
        self.dsde_v2_stages = set()
        self.dsde_v2_gamma = float(dsde_v2_gamma)
        self.dsde_v2_warmup_steps = int(dsde_v2_warmup_steps)
        dsde_v2_stage_emb_dim_spec = dsde_v2_stage_emb_dim
        self.dsde_v2_stage_emb_dim = (
            None
            if dsde_v2_stage_emb_dim_spec is None
            or (
                isinstance(dsde_v2_stage_emb_dim_spec, str)
                and dsde_v2_stage_emb_dim_spec.strip().lower()
                in {"", "auto", "none", "null"}
            )
            else int(dsde_v2_stage_emb_dim_spec)
        )
        self.use_dsde_v3_dynamics_router = parse_bool_value(
            use_dsde_v3_dynamics_router
        )
        self.dsde_v3_stage_spec = dsde_v3_stages
        self.dsde_v3_stages = set()
        self.dsde_v3_warmup_steps = int(dsde_v3_warmup_steps)
        self.dsde_v3_warmup_mode = str(dsde_v3_warmup_mode).strip().lower()
        self.dsde_v3_balance_loss_weight = float(dsde_v3_balance_loss_weight)
        self.dsde_v3_delta_residual_gamma = float(dsde_v3_delta_residual_gamma)
        self.dsde_v3_bc_residual_scale = float(dsde_v3_bc_residual_scale)
        self.dsde_v3_expert_delta_offsets = dsde_v3_expert_delta_offsets
        self.dsde_v3_expert_b_scales = dsde_v3_expert_b_scales
        self.dsde_v3_expert_c_scales = dsde_v3_expert_c_scales
        self.dsde_v3_expert_names = dsde_v3_expert_names
        self.dsde_v3_stage_delta_offset_overrides = parse_stage_string_override_spec(
            dsde_v3_stage_delta_offset_overrides
        )
        self.dsde_v3_stage_b_scale_overrides = parse_stage_string_override_spec(
            dsde_v3_stage_b_scale_overrides
        )
        self.dsde_v3_stage_c_scale_overrides = parse_stage_string_override_spec(
            dsde_v3_stage_c_scale_overrides
        )
        self.dsde_v3_stage_expert_name_overrides = parse_stage_string_override_spec(
            dsde_v3_stage_expert_name_overrides
        )
        self.use_dsde_v4_normalized_dynamics_router = parse_bool_value(
            use_dsde_v4_normalized_dynamics_router
        )
        self.dsde_v4_stage_spec = dsde_v4_stages
        self.dsde_v4_stages = set()
        self.dsde_v4_warmup_steps = int(dsde_v4_warmup_steps)
        self.dsde_v4_warmup_mode = str(dsde_v4_warmup_mode).strip().lower()
        self.dsde_v4_balance_loss_weight = float(dsde_v4_balance_loss_weight)
        self.dsde_v4_max_delta = float(dsde_v4_max_delta)
        self.dsde_v4_max_bc_offset = float(dsde_v4_max_bc_offset)
        self.dsde_v4_delta_scale_init = float(dsde_v4_delta_scale_init)
        self.dsde_v4_bc_scale_init = float(dsde_v4_bc_scale_init)
        self.dsde_v4_time_scale_strength = float(dsde_v4_time_scale_strength)
        self.dsde_v4_load_bias_strength = float(dsde_v4_load_bias_strength)
        self.dsde_v4_load_bias_ema = float(dsde_v4_load_bias_ema)
        self.dsde_v4_expert_directions = dsde_v4_expert_directions
        self.dsde_v4_expert_names = dsde_v4_expert_names
        self.use_dsde_v5_centered_dynamics_router = parse_bool_value(
            use_dsde_v5_centered_dynamics_router
        )
        self.dsde_v5_stage_spec = dsde_v5_stages
        self.dsde_v5_stages = set()
        self.dsde_v5_warmup_steps = int(dsde_v5_warmup_steps)
        self.dsde_v5_warmup_mode = str(dsde_v5_warmup_mode).strip().lower()
        self.dsde_v5_balance_loss_weight = float(dsde_v5_balance_loss_weight)
        self.dsde_v5_max_delta_center = float(dsde_v5_max_delta_center)
        self.dsde_v5_max_delta_width = float(dsde_v5_max_delta_width)
        self.dsde_v5_max_bc_center = float(dsde_v5_max_bc_center)
        self.dsde_v5_max_bc_width = float(dsde_v5_max_bc_width)
        self.dsde_v5_width_scale_init = float(dsde_v5_width_scale_init)
        self.dsde_v5_time_scale_strength = float(dsde_v5_time_scale_strength)
        self.dsde_v5_load_bias_strength = float(dsde_v5_load_bias_strength)
        self.dsde_v5_load_bias_ema = float(dsde_v5_load_bias_ema)
        self.dsde_v5_expert_anchors = dsde_v5_expert_anchors
        self.dsde_v5_expert_names = dsde_v5_expert_names
        self.use_integrated_scan_context_router_v2 = parse_bool_value(
            use_integrated_scan_context_router_v2
        )
        self.use_integrated_scan_context_router_v1 = (
            parse_bool_value(use_integrated_scan_context_router_v1)
            or self.use_integrated_scan_context_router_v2
        )
        self.integrated_scan_context_stage_spec = integrated_scan_context_stages
        self.integrated_scan_context_stages = set()
        integrated_scan_context_hidden_dim_spec = integrated_scan_context_hidden_dim
        self.integrated_scan_context_hidden_dim = (
            None
            if integrated_scan_context_hidden_dim_spec is None
            or (
                isinstance(integrated_scan_context_hidden_dim_spec, str)
                and integrated_scan_context_hidden_dim_spec.strip().lower()
                in {"", "auto", "none", "null"}
            )
            else int(integrated_scan_context_hidden_dim_spec)
        )
        integrated_scan_context_stage_emb_dim_spec = (
            integrated_scan_context_stage_emb_dim
        )
        self.integrated_scan_context_stage_emb_dim = (
            None
            if integrated_scan_context_stage_emb_dim_spec is None
            or (
                isinstance(integrated_scan_context_stage_emb_dim_spec, str)
                and integrated_scan_context_stage_emb_dim_spec.strip().lower()
                in {"", "auto", "none", "null"}
            )
            else int(integrated_scan_context_stage_emb_dim_spec)
        )
        self.integrated_scan_context_context_mode = str(
            integrated_scan_context_context_mode
        ).strip().lower()
        self.integrated_scan_context_context_bias_scale = float(
            integrated_scan_context_context_bias_scale
        )
        self.integrated_scan_context_context_warmup_steps = int(
            integrated_scan_context_context_warmup_steps
        )
        self.integrated_scan_context_stage_role_prior_strength = float(
            integrated_scan_context_stage_role_prior_strength
        )
        self.integrated_scan_context_alignment_loss_weight = float(
            integrated_scan_context_alignment_loss_weight
        )
        self.integrated_scan_context_alignment_warmup_steps = int(
            integrated_scan_context_alignment_warmup_steps
        )
        dsde_v3_stage_emb_dim_spec = dsde_v3_stage_emb_dim
        self.dsde_v3_stage_emb_dim = (
            None
            if dsde_v3_stage_emb_dim_spec is None
            or (
                isinstance(dsde_v3_stage_emb_dim_spec, str)
                and dsde_v3_stage_emb_dim_spec.strip().lower()
                in {"", "auto", "none", "null"}
            )
            else int(dsde_v3_stage_emb_dim_spec)
        )
        dsde_v4_stage_emb_dim_spec = dsde_v4_stage_emb_dim
        self.dsde_v4_stage_emb_dim = (
            None
            if dsde_v4_stage_emb_dim_spec is None
            or (
                isinstance(dsde_v4_stage_emb_dim_spec, str)
                and dsde_v4_stage_emb_dim_spec.strip().lower()
                in {"", "auto", "none", "null"}
            )
            else int(dsde_v4_stage_emb_dim_spec)
        )
        dsde_v5_stage_emb_dim_spec = dsde_v5_stage_emb_dim
        self.dsde_v5_stage_emb_dim = (
            None
            if dsde_v5_stage_emb_dim_spec is None
            or (
                isinstance(dsde_v5_stage_emb_dim_spec, str)
                and dsde_v5_stage_emb_dim_spec.strip().lower()
                in {"", "auto", "none", "null"}
            )
            else int(dsde_v5_stage_emb_dim_spec)
        )
        self.fusion_prediction_head_type = fusion_prediction_head_type
        self.fusion_logging_verbose = fusion_logging_verbose
        self.highres_stage_depth = highres_stage_depth
        self.bottleneck_stage_depth = bottleneck_stage_depth
        self.downsample_use_premix = bool(downsample_use_premix)
        self.downsample_premix_depth = int(downsample_premix_depth)
        self.downsample_conv_type = downsample_conv_type
        self.highres_local_conv_depth = int(highres_local_conv_depth)
        self.highres_local_conv_type = highres_local_conv_type
        self.prediction_head_conv_depth = int(prediction_head_conv_depth)
        self.prediction_head_conv_type = prediction_head_conv_type
        self.final_skip_refiner_depth = int(final_skip_refiner_depth)
        self.final_skip_refiner_conv_type = final_skip_refiner_conv_type
        self.final_skip_refiner_use_channel_gate = bool(final_skip_refiner_use_channel_gate)
        self.final_skip_refiner_use_spatial_gate = bool(final_skip_refiner_use_spatial_gate)
        self.use_aux_4x4_context = bool(use_aux_4x4_context)
        aux_4x4_inject_target = str(aux_4x4_inject_target).strip().lower()
        if aux_4x4_inject_target in {"anchor", "decoder", "decoder_anchor"}:
            aux_4x4_inject_target = "decoder_anchor"
        elif aux_4x4_inject_target in {"final", "final_map", "head", "prediction_head"}:
            aux_4x4_inject_target = "final_map"
        else:
            raise ValueError(
                "aux_4x4_inject_target must be decoder_anchor or final_map, "
                f"got {aux_4x4_inject_target!r}"
            )
        self.aux_4x4_inject_target = aux_4x4_inject_target
        self.aux_4x4_context_resolution = int(aux_4x4_context_resolution)
        self.aux_4x4_target_resolution_spec = aux_4x4_target_resolution
        self.aux_4x4_target_resolution = None
        self.aux_4x4_prepool_depth = int(aux_4x4_prepool_depth)
        self.aux_4x4_context_depth = int(aux_4x4_context_depth)
        self.aux_4x4_fusion_depth = int(aux_4x4_fusion_depth)
        self.aux_4x4_conv_type = aux_4x4_conv_type
        self.aux_4x4_upsample_mode = aux_4x4_upsample_mode
        self.aux_4x4_use_timestep_gate = bool(aux_4x4_use_timestep_gate)
        self.aux_4x4_residual_scale_multiplier = float(
            aux_4x4_residual_scale_multiplier
        )
        self.use_factorized_top4_router = bool(use_factorized_top4_router)
        self.routed_stage_resolution_spec = routed_stage_resolutions
        self.routed_stage_count = int(routed_stage_count)
        self.include_anchor_in_stage_router = bool(include_anchor_in_stage_router)
        self.routed_stage_resolutions = []
        self.stage_router_top_k = int(stage_router_top_k)
        self.stage_router_weight_floor = float(stage_router_weight_floor)
        self.stage_router_max_weight = (
            None if stage_router_max_weight is None else float(stage_router_max_weight)
        )
        self.stage_router_weight_mode = str(stage_router_weight_mode).strip().lower()
        if self.stage_router_weight_mode in {"prob", "probability", "weighted"}:
            self.stage_router_weight_mode = "equal_selection"
        elif self.stage_router_weight_mode in {
            "selection",
            "mask",
            "hard",
            "equal",
            "equal_selection",
        }:
            self.stage_router_weight_mode = "equal_selection"
        else:
            raise ValueError(
                "stage_router_weight_mode must be 'equal_selection', "
                f"got {stage_router_weight_mode!r}"
            )
        self.stage_router_weight_floor = 0.0
        self.use_mamba_size_router = bool(use_mamba_size_router)
        self.mamba_size_router_stage_spec = mamba_size_router_stages
        self.mamba_size_router_stages = set()
        self.encoder_mamba_size_presets = parse_compute_preset_spec(
            encoder_mamba_size_presets
            if encoder_mamba_size_presets is not None
            else mamba_size_presets
        )
        self.fusion_mamba_size_presets = parse_compute_preset_spec(
            fusion_mamba_size_presets
            if fusion_mamba_size_presets is not None
            else mamba_size_presets
        )
        self.encoder_mamba_size_preset_overrides = (
            parse_stage_compute_preset_override_spec(
                encoder_mamba_size_preset_overrides
            )
        )
        self.fusion_mamba_size_preset_overrides = (
            parse_stage_compute_preset_override_spec(
                fusion_mamba_size_preset_overrides
            )
        )
        self.mamba_size_presets = self.encoder_mamba_size_presets
        self.mamba_size_router_top_k = int(mamba_size_router_top_k)
        self.mamba_size_router_weight_mode = str(mamba_size_router_weight_mode).strip().lower()
        if self.mamba_size_router_weight_mode in {"prob", "probability", "weighted"}:
            self.mamba_size_router_weight_mode = "selection"
        elif self.mamba_size_router_weight_mode in {"selection", "mask", "hard"}:
            self.mamba_size_router_weight_mode = "selection"
        else:
            raise ValueError(
                "mamba_size_router_weight_mode must be 'selection', "
                f"got {mamba_size_router_weight_mode!r}"
            )
        self.use_compression_router = bool(use_compression_router)
        self.compression_router_stage_spec = compression_router_stages
        self.compression_router_stages = set()
        self.use_phase_fold_cmr = parse_bool_value(use_phase_fold_cmr)
        self.phase_fold_cmr_stage_spec = phase_fold_cmr_stages
        self.phase_fold_cmr_stages = set()
        self.phase_fold_cmr_hidden_multipliers = (
            PhaseFoldCMRDownsample2d._parse_hidden_multipliers(
                phase_fold_cmr_hidden_multipliers
            )
        )
        self.phase_fold_cmr_routing_mode = str(phase_fold_cmr_routing_mode).strip().lower()
        self.phase_fold_cmr_temperature = float(phase_fold_cmr_temperature)
        self.phase_fold_cmr_balance_loss_weight = float(
            phase_fold_cmr_balance_loss_weight
        )
        self.phase_fold_cmr_logit_l2_weight = float(phase_fold_cmr_logit_l2_weight)
        self.phase_fold_cmr_expert_names = phase_fold_cmr_expert_names
        self.phase_fold_cmr_use_feature_stats = parse_bool_value(
            phase_fold_cmr_use_feature_stats
        )
        self.phase_fold_cmr_warmup_steps = int(phase_fold_cmr_warmup_steps)
        self.phase_fold_cmr_expert_conv_depths = phase_fold_cmr_expert_conv_depths
        self.phase_fold_cmr_expert_conv_type = str(
            phase_fold_cmr_expert_conv_type
        ).strip().lower()
        self.use_integrated_router_controller = bool(use_integrated_router_controller)
        self.integrated_controller_stage_top_k = (
            self.stage_router_top_k
            if integrated_controller_stage_top_k is None
            else int(integrated_controller_stage_top_k)
        )
        integrated_controller_hidden_dim_spec = integrated_controller_hidden_dim
        self.integrated_controller_hidden_dim = (
            None
            if integrated_controller_hidden_dim_spec is None
            or (
                isinstance(integrated_controller_hidden_dim_spec, str)
                and integrated_controller_hidden_dim_spec.strip().lower()
                in {"", "auto", "none", "null"}
            )
            else int(integrated_controller_hidden_dim_spec)
        )
        self.integrated_controller_use_channel_gate = bool(
            integrated_controller_use_channel_gate
        )
        self.integrated_controller_channel_gate_scale = float(
            integrated_controller_channel_gate_scale
        )
        self.integrated_controller_stage_select_mode = str(
            integrated_controller_stage_select_mode
        ).strip().lower()
        if self.integrated_controller_stage_select_mode in {
            "topk",
            "top_k",
            "fixed_topk",
            "fixed",
        }:
            self.integrated_controller_stage_select_mode = "topk"
        elif self.integrated_controller_stage_select_mode in {
            "adaptive_topk",
            "adaptive_top_k",
            "variable_topk",
            "variable_top_k",
            "learned_k",
        }:
            self.integrated_controller_stage_select_mode = "adaptive_topk"
        elif self.integrated_controller_stage_select_mode in {
            "adaptive",
            "threshold",
            "sigmoid",
            "independent",
        }:
            self.integrated_controller_stage_select_mode = "adaptive"
        elif self.integrated_controller_stage_select_mode in {
            "relu",
            "relu_gate",
            "relu_routing",
            "relu_threshold",
            "ssr_relu",
            "remoe",
            "remoe_relu",
        }:
            self.integrated_controller_stage_select_mode = "relu"
        threshold_spec = (
            str(integrated_controller_stage_select_threshold).strip().lower()
        )
        self.integrated_controller_stage_select_threshold_mode = "fixed"
        if threshold_spec in {
            "mean",
            "avg",
            "average",
            "prob_mean",
            "prob_avg",
            "probability_mean",
            "probability_avg",
            "stage_prob_mean",
            "stage_probability_mean",
            "running_prob_mean",
            "cumulative_prob_mean",
        }:
            self.integrated_controller_stage_select_threshold = threshold_spec
            self.integrated_controller_stage_select_threshold_value = 0.0
            self.integrated_controller_stage_select_threshold_mode = (
                "cumulative_prob_mean"
            )
        else:
            self.integrated_controller_stage_select_threshold = float(
                integrated_controller_stage_select_threshold
            )
            self.integrated_controller_stage_select_threshold_value = float(
                self.integrated_controller_stage_select_threshold
            )
        self.integrated_controller_stage_select_threshold_margin = float(
            integrated_controller_stage_select_threshold_margin
        )
        self.integrated_controller_stage_select_warmup_steps = int(
            integrated_controller_stage_select_warmup_steps
        )
        self.integrated_controller_stage_select_warmup_min_selected = int(
            integrated_controller_stage_select_warmup_min_selected
        )
        self.integrated_controller_stage_select_warmup_threshold_margin = float(
            integrated_controller_stage_select_warmup_threshold_margin
        )
        self.integrated_controller_stage_min_selected = int(
            integrated_controller_stage_min_selected
        )
        self.integrated_controller_stage_balance_mode = str(
            integrated_controller_stage_balance_mode
        ).strip().lower()
        self.integrated_controller_stage_use_scale_prior_context = bool(
            integrated_controller_stage_use_scale_prior_context
        )
        self.use_upfront_encoder_routing_plan = parse_bool_value(
            use_upfront_encoder_routing_plan
        )
        self.upfront_encoder_routing_cmr_to_edr_scale = float(
            upfront_encoder_routing_cmr_to_edr_scale
        )
        if self.integrated_controller_stage_balance_mode in {
            "",
            "none",
            "off",
            "false",
            "0",
        }:
            self.integrated_controller_stage_balance_mode = "none"
        elif self.integrated_controller_stage_balance_mode in {
            "batch",
            "balanced",
            "balance",
        }:
            self.integrated_controller_stage_balance_mode = "batch"
        elif self.integrated_controller_stage_balance_mode in {
            "batch_center",
            "batch_centered",
        }:
            self.integrated_controller_stage_balance_mode = "batch_center"
        elif self.integrated_controller_stage_balance_mode in {
            "center",
            "centered",
            "logit_center",
            "logit_centered",
        }:
            self.integrated_controller_stage_balance_mode = "logit_center"
        self.use_dynamic_bottleneck = bool(use_dynamic_bottleneck)
        self.use_dynamic_bottleneck_batch1_fast_path = parse_bool_value(
            use_dynamic_bottleneck_batch1_fast_path
        )
        self.dynamic_bottleneck_candidate_spec = dynamic_bottleneck_candidate_stages
        self.dynamic_bottleneck_candidates = []
        self.dynamic_bottleneck_candidates_ascending = []
        requested_encoder_mamba_depth_router = (
            self.use_integrated_router_controller
            if use_encoder_mamba_depth_router is None
            else bool(use_encoder_mamba_depth_router)
        )
        self.use_encoder_mamba_depth_router_v2 = bool(
            use_encoder_mamba_depth_router_v2
        )
        self.use_encoder_mamba_depth_router_v3 = bool(
            use_encoder_mamba_depth_router_v3
        )
        self.use_encoder_mamba_depth_router_v4 = bool(
            use_encoder_mamba_depth_router_v4
        )
        self.use_encoder_mamba_depth_router_prefix_efficient = parse_bool_value(
            use_encoder_mamba_depth_router_prefix_efficient
        )
        self.use_encoder_mamba_depth_router = (
            requested_encoder_mamba_depth_router
            or self.use_encoder_mamba_depth_router_v2
            or self.use_encoder_mamba_depth_router_v3
            or self.use_encoder_mamba_depth_router_v4
        )
        self.encoder_mamba_depth_router_stage_spec = encoder_mamba_depth_router_stages
        self.encoder_mamba_depth_router_stages = set()
        self.encoder_mamba_depth_router_top_k = int(encoder_mamba_depth_router_top_k)
        encoder_mamba_depth_router_v2_hidden_dim_spec = (
            encoder_mamba_depth_router_v2_hidden_dim
        )
        self.encoder_mamba_depth_router_v2_hidden_dim = (
            max(64, self.embed_dim // 2)
            if encoder_mamba_depth_router_v2_hidden_dim_spec is None
            or (
                isinstance(encoder_mamba_depth_router_v2_hidden_dim_spec, str)
                and encoder_mamba_depth_router_v2_hidden_dim_spec.strip().lower()
                in {"", "auto", "none", "null"}
            )
            else int(encoder_mamba_depth_router_v2_hidden_dim_spec)
        )
        self.encoder_mamba_depth_router_v2_channel_residual_scale = float(
            encoder_mamba_depth_router_v2_channel_residual_scale
        )
        self.encoder_mamba_depth_router_v2_warmup_steps = int(
            encoder_mamba_depth_router_v2_warmup_steps
        )
        self.encoder_mamba_depth_router_v2_exploration_prob = float(
            encoder_mamba_depth_router_v2_exploration_prob
        )
        self.encoder_mamba_depth_router_v2_exploration_decay_steps = int(
            encoder_mamba_depth_router_v2_exploration_decay_steps
        )
        self.encoder_mamba_depth_router_v3_prior_alpha = float(
            encoder_mamba_depth_router_v3_prior_alpha
        )
        self.encoder_mamba_depth_router_v3_prior_alpha_end = float(
            encoder_mamba_depth_router_v3_prior_alpha_end
        )
        self.encoder_mamba_depth_router_v3_prior_decay_steps = int(
            encoder_mamba_depth_router_v3_prior_decay_steps
        )
        self.encoder_mamba_depth_router_v3_prior_temperature = float(
            encoder_mamba_depth_router_v3_prior_temperature
        )
        self.encoder_mamba_depth_router_v3_logit_limit = float(
            encoder_mamba_depth_router_v3_logit_limit
        )
        self.encoder_mamba_depth_router_v3_route_loss_weight = float(
            encoder_mamba_depth_router_v3_route_loss_weight
        )
        self.encoder_mamba_depth_router_v3_depth_loss_weight = float(
            encoder_mamba_depth_router_v3_depth_loss_weight
        )
        self.encoder_mamba_depth_router_v3_logit_l2_weight = float(
            encoder_mamba_depth_router_v3_logit_l2_weight
        )
        self.encoder_mamba_depth_router_v4_balance_loss_weight = float(
            encoder_mamba_depth_router_v4_balance_loss_weight
        )
        self.latest_router_aux_loss = None
        self.latest_scan_router_aux_loss = None
        self.latest_scan_router_aux_loss = None
        self.latest_dsde_aux_loss = None
        self.latest_dsde_v3_aux_loss = None
        self.latest_dsde_v4_aux_loss = None
        self.latest_dsde_v5_aux_loss = None
        self.latest_integrated_scan_context_aux_loss = None
        self.latest_hierarchy_stats = {}
        self.latest_fusion_stats = {}
        self.latest_backbone_stats = {}
        self.latest_factorized_router_stats = {}
        self.collect_runtime_stats = True
        self.disabled_stage_resolutions = set()
        self.force_stage_gate_values = {}
        self.gate_floor = None
        if str(device) == "cpu":
            fused_add_norm = False
            rms_norm = False

        if video_frames != 0:
            raise NotImplementedError("HierarchicalMambaHybrid currently supports images only")
        if hierarchical_output_mode not in {"prediction", "context"}:
            raise ValueError(
                f"Unsupported hierarchical_output_mode: {hierarchical_output_mode}"
            )
        if fusion_anchor_resolution <= 0:
            raise ValueError(
                f"fusion_anchor_resolution must be positive, got {fusion_anchor_resolution}"
            )
        if self.decoder_anchor_resolution <= 0:
            raise ValueError(
                "decoder_anchor_resolution must be positive, "
                f"got {self.decoder_anchor_resolution}"
            )
        if fusion_stage_dim <= 0:
            raise ValueError(f"fusion_stage_dim must be positive, got {fusion_stage_dim}")
        if hierarchy_stage_depth <= 0:
            raise ValueError(
                f"hierarchy_stage_depth must be positive, got {hierarchy_stage_depth}"
            )
        if highres_stage_depth <= 0:
            raise ValueError(
                f"highres_stage_depth must be positive, got {highres_stage_depth}"
            )
        if bottleneck_stage_depth <= 0:
            raise ValueError(
                f"bottleneck_stage_depth must be positive, got {bottleneck_stage_depth}"
            )
        if fusion_block_depth <= 0:
            raise ValueError(
                f"fusion_block_depth must be positive, got {fusion_block_depth}"
            )
        if self.fusion_conv_depth < 0:
            raise ValueError(
                f"fusion_conv_depth must be non-negative, got {fusion_conv_depth}"
            )
        if self.fusion_pre_mamba_conv_depth < 0:
            raise ValueError(
                "fusion_pre_mamba_conv_depth must be non-negative, "
                f"got {fusion_pre_mamba_conv_depth}"
            )
        if self.fusion_post_mamba_conv_depth < 0:
            raise ValueError(
                "fusion_post_mamba_conv_depth must be non-negative, "
                f"got {fusion_post_mamba_conv_depth}"
            )
        if self.anchor_builder_depth <= 0:
            raise ValueError(
                f"anchor_builder_depth must be positive, got {self.anchor_builder_depth}"
            )
        for resolution, window_size in self.local_mamba_window_size_overrides.items():
            if window_size <= 0:
                raise ValueError(
                    "local_mamba_window_size_overrides values must be positive, "
                    f"got {resolution}:{window_size}"
                )
        if self.downsample_premix_depth < 0:
            raise ValueError(
                "downsample_premix_depth must be non-negative, "
                f"got {downsample_premix_depth}"
            )
        for name, conv_type in {
            "downsample_conv_type": self.downsample_conv_type,
            "highres_local_conv_type": self.highres_local_conv_type,
            "prediction_head_conv_type": self.prediction_head_conv_type,
            "final_skip_refiner_conv_type": self.final_skip_refiner_conv_type,
            "aux_4x4_conv_type": self.aux_4x4_conv_type,
        }.items():
            valid_conv_types = {"standard", "separable"}
            if name == "downsample_conv_type":
                valid_conv_types = valid_conv_types | {"phase_fold_mlp"}
            if conv_type not in valid_conv_types:
                raise ValueError(
                    f"{name} must be one of {sorted(valid_conv_types)}, "
                    f"got {conv_type!r}"
                )
        if self.use_phase_fold_cmr:
            if self.downsample_conv_type != "phase_fold_mlp":
                raise ValueError(
                    "phase_fold_cmr requires downsample_conv_type='phase_fold_mlp', "
                    f"got {self.downsample_conv_type!r}"
                )
            if len(self.phase_fold_cmr_hidden_multipliers) != 3:
                raise ValueError(
                    "phase_fold_cmr_hidden_multipliers must provide "
                    "semantic/base/detail ratios, e.g. '1,2,4'"
                )
        if self.highres_local_conv_depth < 0:
            raise ValueError(
                f"highres_local_conv_depth must be non-negative, got {highres_local_conv_depth}"
            )
        if self.prediction_head_conv_depth < 0:
            raise ValueError(
                "prediction_head_conv_depth must be non-negative, "
                f"got {prediction_head_conv_depth}"
            )
        if self.final_skip_refiner_depth < 0:
            raise ValueError(
                "final_skip_refiner_depth must be non-negative, "
                f"got {final_skip_refiner_depth}"
            )
        if self.aux_4x4_context_resolution <= 0:
            raise ValueError(
                "aux_4x4_context_resolution must be positive, "
                f"got {aux_4x4_context_resolution}"
            )
        if self.aux_4x4_prepool_depth < 0:
            raise ValueError(
                "aux_4x4_prepool_depth must be non-negative, "
                f"got {aux_4x4_prepool_depth}"
            )
        if self.aux_4x4_context_depth < 0:
            raise ValueError(
                "aux_4x4_context_depth must be non-negative, "
                f"got {aux_4x4_context_depth}"
            )
        if self.aux_4x4_fusion_depth < 0:
            raise ValueError(
                "aux_4x4_fusion_depth must be non-negative, "
                f"got {aux_4x4_fusion_depth}"
            )
        if self.aux_4x4_upsample_mode not in {"nearest", "bilinear", "bicubic"}:
            raise ValueError(
                "aux_4x4_upsample_mode must be nearest, bilinear, or bicubic, "
                f"got {aux_4x4_upsample_mode!r}"
            )
        if self.stage_router_top_k <= 0:
            raise ValueError(
                f"stage_router_top_k must be positive, got {stage_router_top_k}"
            )
        if self.use_factorized_top4_router and self.stage_router_top_k < 2:
            raise ValueError(
                "stage_router_top_k=1 disables multi-stage routing and is not "
                "supported for this factorized-router preset."
            )
        if self.routed_stage_count <= 0:
            raise ValueError(
                f"routed_stage_count must be positive, got {routed_stage_count}"
            )
        if not 0.0 <= self.stage_router_weight_floor < 1.0:
            raise ValueError(
                "stage_router_weight_floor must be in [0, 1), "
                f"got {stage_router_weight_floor}"
            )
        if self.stage_router_max_weight is not None and self.stage_router_max_weight <= 0:
            raise ValueError(
                "stage_router_max_weight must be positive or null, "
                f"got {stage_router_max_weight}"
            )
        if (
            self.stage_router_weight_mode == "equal_selection"
            and self.stage_router_weight_floor > 0
        ):
            raise ValueError(
                "stage_router_weight_floor must be 0 when "
                "stage_router_weight_mode='equal_selection'"
            )
        if self.use_mamba_size_router and not self.encoder_mamba_size_presets:
            raise ValueError("encoder_mamba_size_presets must not be empty when enabled")
        if self.use_mamba_size_router and not self.fusion_mamba_size_presets:
            raise ValueError("fusion_mamba_size_presets must not be empty when enabled")
        if self.mamba_size_router_top_k <= 0:
            raise ValueError(
                "mamba_size_router_top_k must be positive, "
                f"got {mamba_size_router_top_k}"
            )
        if self.use_integrated_router_controller and self.use_mamba_size_router:
            raise ValueError(
                "integrated router controller does not include mamba-size routing; "
                "set use_mamba_size_router=false"
            )
        if (
            self.use_encoder_mamba_depth_router
            and not self.use_encoder_mamba_depth_router_v2
            and not self.use_encoder_mamba_depth_router_v3
            and not self.use_integrated_router_controller
        ):
            raise ValueError(
                "encoder_mamba_depth_router requires use_integrated_router_controller=true"
            )
        if self.encoder_mamba_depth_router_top_k != 1:
            raise ValueError(
                "encoder_mamba_depth_router_top_k must be 1 for sparse depth routing, "
                f"got {self.encoder_mamba_depth_router_top_k}"
            )
        if self.integrated_controller_stage_top_k <= 0:
            raise ValueError(
                "integrated_controller_stage_top_k must be positive, "
                f"got {self.integrated_controller_stage_top_k}"
            )
        for resolution, depth in self.fusion_stage_depth_overrides.items():
            if depth <= 0:
                raise ValueError(
                    f"fusion_stage_depth_overrides[{resolution}] must be positive, got {depth}"
                )
        for resolution, dim in self.fusion_stage_dim_overrides.items():
            if dim <= 0:
                raise ValueError(
                    f"fusion_stage_dim_overrides[{resolution}] must be positive, got {dim}"
                )

        num_patches = (img_dim // patch_size) ** 2
        self.patch_side_len = int(math.sqrt(num_patches))
        self.hierarchy_input_size = (self.patch_side_len, self.patch_side_len)
        if fusion_anchor_resolution > self.patch_side_len:
            raise ValueError(
                "fusion_anchor_resolution must not exceed the token resolution, "
                f"got {fusion_anchor_resolution} > {self.patch_side_len}"
            )
        if self.decoder_anchor_resolution > self.patch_side_len:
            raise ValueError(
                "decoder_anchor_resolution must not exceed the token resolution, "
                f"got {self.decoder_anchor_resolution} > {self.patch_side_len}"
            )
        if self.decoder_anchor_resolution < fusion_anchor_resolution:
            raise ValueError(
                "decoder_anchor_resolution must be >= bottleneck resolution, "
                f"got {self.decoder_anchor_resolution} < {fusion_anchor_resolution}"
            )
        target_resolution_spec = self.aux_4x4_target_resolution_spec
        if target_resolution_spec in {None, "", "auto", 0, "0"}:
            self.aux_4x4_target_resolution = (
                self.decoder_anchor_resolution
                if self.aux_4x4_inject_target == "decoder_anchor"
                else self.patch_side_len
            )
        elif target_resolution_spec in {"decoder_anchor", "anchor", "decoder"}:
            self.aux_4x4_target_resolution = self.decoder_anchor_resolution
        elif target_resolution_spec in {"final", "final_map", "head", "prediction_head"}:
            self.aux_4x4_target_resolution = self.patch_side_len
        else:
            self.aux_4x4_target_resolution = int(target_resolution_spec)
        if self.use_aux_4x4_context:
            expected_aux_target_resolution = (
                self.decoder_anchor_resolution
                if self.aux_4x4_inject_target == "decoder_anchor"
                else self.patch_side_len
            )
            if self.aux_4x4_target_resolution != expected_aux_target_resolution:
                raise ValueError(
                    "aux_4x4_target_resolution does not match "
                    f"{self.aux_4x4_inject_target}: got "
                    f"{self.aux_4x4_target_resolution}, expected "
                    f"{expected_aux_target_resolution}"
                )

        if video_frames == 0:
            self.x_embedder = (
                PatchEmbed(img_dim, patch_size, in_channels, embed_dim, bias=True)
                .to(device)
                .to(dtype)
            )
        else:
            self.x_embedder = (
                PatchEmbed_Video(img_dim, patch_size, in_channels, embed_dim, bias=True)
                .to(device)
                .to(dtype)
            )
        self.t_embedder = (
            TimestepEmbedder(self.embed_dim, dtype=dtype).to(device).to(dtype)
        )

        if has_text:
            self.y_embedder = nn.Linear(d_context, embed_dim).to(device).to(dtype)
        elif num_classes > 0:
            self.y_embedder = (
                LabelEmbedder(num_classes, hidden_size=embed_dim, dropout_prob=0.0)
                .to(device)
                .to(dtype)
            )
        else:
            self.y_embedder = None
        self.has_text = has_text
        self.num_classes = num_classes

        if self.use_pe == 1:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, num_patches, embed_dim, device=device, dtype=dtype),
                requires_grad=False,
            )
        elif self.use_pe == 2:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, num_patches, embed_dim, device=device, dtype=dtype)
            )
        elif self.use_pe == 0:
            self.pos_embed = None
        else:
            raise ValueError("use_pe should be 0, 1, or 2")

        self.hierarchy_stage_layout = []
        current_resolution = self.patch_side_len
        current_stride = self.first_layer_stride
        while current_resolution > fusion_anchor_resolution:
            if current_resolution % current_stride != 0:
                raise ValueError(
                    "Hybrid hierarchy requires exact divisibility at each transition. "
                    f"resolution={current_resolution}, stride={current_stride}"
                )
            next_resolution = current_resolution // current_stride
            self.hierarchy_stage_layout.append(
                {
                    "layer_idx": len(self.hierarchy_stage_layout),
                    "input_resolution": (current_resolution, current_resolution),
                    "output_resolution": (next_resolution, next_resolution),
                    "stride": current_stride,
                }
            )
            current_resolution = next_resolution
            current_stride = self.hierarchy_stride
            if hierarchy_max_stages is not None and len(self.hierarchy_stage_layout) >= hierarchy_max_stages:
                break

        if current_resolution != fusion_anchor_resolution:
            raise ValueError(
                "Hybrid hierarchy must reach the configured bottleneck resolution. "
                f"Reached {current_resolution}, expected {fusion_anchor_resolution}."
            )

        self.hierarchy_final_resolution = (fusion_anchor_resolution, fusion_anchor_resolution)
        self.hierarchy_reaches_global_context = self.hierarchy_final_resolution == (1, 1)
        available_routed_stage_resolutions = [self.patch_side_len]
        available_routed_stage_resolutions.extend(
            layout["output_resolution"][0]
            for layout in self.hierarchy_stage_layout
            if (
                layout["output_resolution"][0] > self.fusion_anchor_resolution
                or self.include_anchor_in_stage_router
            )
        )
        auto_routed_stage_resolutions = list(available_routed_stage_resolutions)
        auto_routed_stage_resolutions = auto_routed_stage_resolutions[
            : self.routed_stage_count
        ]
        auto_compression_stage_resolutions = [
            layout["output_resolution"][0]
            for layout in self.hierarchy_stage_layout
        ]
        auto_encoder_depth_router_resolutions = [self.patch_side_len]
        auto_encoder_depth_router_resolutions.extend(auto_compression_stage_resolutions)
        self.routed_stage_resolutions = resolve_stage_spec(
            self.routed_stage_resolution_spec,
            auto_routed_stage_resolutions,
        )
        self.mamba_size_router_stages = set(
            resolve_stage_spec(
                self.mamba_size_router_stage_spec,
                auto_routed_stage_resolutions,
            )
        )
        self.compression_router_stages = set(
            resolve_stage_spec(
                self.compression_router_stage_spec,
                auto_compression_stage_resolutions,
            )
        )
        self.phase_fold_cmr_stages = set(
            resolve_stage_spec(
                self.phase_fold_cmr_stage_spec,
                auto_compression_stage_resolutions,
            )
        )
        self.encoder_mamba_depth_router_stages = set(
            resolve_stage_spec(
                self.encoder_mamba_depth_router_stage_spec,
                auto_encoder_depth_router_resolutions,
            )
        )
        self.scan_type_router_stages = set(
            resolve_stage_spec(
                self.scan_type_router_stage_spec,
                auto_encoder_depth_router_resolutions,
            )
        )
        self.dsde_stages = set(
            resolve_stage_spec(
                self.dsde_stage_spec,
                [16, 8],
            )
        )
        self.dsde_v2_stages = set(
            resolve_stage_spec(
                self.dsde_v2_stage_spec,
                [16, 8],
            )
        )
        self.dsde_v3_stages = set(
            resolve_stage_spec(
                self.dsde_v3_stage_spec,
                [16, 8],
            )
        )
        self.dsde_v4_stages = set(
            resolve_stage_spec(
                self.dsde_v4_stage_spec,
                [16, 8],
            )
        )
        self.dsde_v5_stages = set(
            resolve_stage_spec(
                self.dsde_v5_stage_spec,
                [16, 8],
            )
        )
        self.integrated_scan_context_stages = set(
            resolve_stage_spec(
                self.integrated_scan_context_stage_spec,
                sorted(self.dsde_v3_stages, reverse=True),
            )
        )
        valid_router_resolutions = set(available_routed_stage_resolutions)
        invalid_routed_resolutions = sorted(
            set(self.routed_stage_resolutions) - valid_router_resolutions
        )
        invalid_mamba_router_resolutions = sorted(
            self.mamba_size_router_stages - valid_router_resolutions
        )
        invalid_compression_router_resolutions = sorted(
            self.compression_router_stages - set(auto_compression_stage_resolutions)
        )
        invalid_phase_fold_cmr_resolutions = sorted(
            self.phase_fold_cmr_stages - set(auto_compression_stage_resolutions)
        )
        invalid_depth_router_resolutions = sorted(
            self.encoder_mamba_depth_router_stages
            - set(auto_encoder_depth_router_resolutions)
        )
        invalid_scan_type_router_resolutions = sorted(
            self.scan_type_router_stages - set(auto_encoder_depth_router_resolutions)
        )
        invalid_dsde_resolutions = sorted(
            self.dsde_stages - set(auto_encoder_depth_router_resolutions)
        )
        invalid_dsde_v2_resolutions = sorted(
            self.dsde_v2_stages - set(auto_encoder_depth_router_resolutions)
        )
        invalid_dsde_v3_resolutions = sorted(
            self.dsde_v3_stages - set(auto_encoder_depth_router_resolutions)
        )
        invalid_dsde_v4_resolutions = sorted(
            self.dsde_v4_stages - set(auto_encoder_depth_router_resolutions)
        )
        invalid_dsde_v5_resolutions = sorted(
            self.dsde_v5_stages - set(auto_encoder_depth_router_resolutions)
        )
        invalid_integrated_scan_context_resolutions = sorted(
            self.integrated_scan_context_stages
            - set(auto_encoder_depth_router_resolutions)
        )
        if invalid_routed_resolutions:
            raise ValueError(
                "routed_stage_resolutions includes resolutions outside the current "
                f"pyramid: {invalid_routed_resolutions}; "
                f"valid={sorted(valid_router_resolutions, reverse=True)}"
            )
        if invalid_mamba_router_resolutions:
            raise ValueError(
                "mamba_size_router_stages includes resolutions outside the current "
                f"pyramid: {invalid_mamba_router_resolutions}; "
                f"valid={sorted(valid_router_resolutions, reverse=True)}"
            )
        if invalid_compression_router_resolutions:
            raise ValueError(
                "compression_router_stages includes transition outputs outside the "
                f"current pyramid: {invalid_compression_router_resolutions}; "
                f"valid={sorted(auto_compression_stage_resolutions, reverse=True)}"
            )
        if invalid_phase_fold_cmr_resolutions:
            raise ValueError(
                "phase_fold_cmr_stages includes transition outputs outside the "
                f"current pyramid: {invalid_phase_fold_cmr_resolutions}; "
                f"valid={sorted(auto_compression_stage_resolutions, reverse=True)}"
            )
        if invalid_depth_router_resolutions:
            raise ValueError(
                "encoder_mamba_depth_router_stages includes resolutions outside the "
                f"current encoder pyramid: {invalid_depth_router_resolutions}; "
                f"valid={sorted(auto_encoder_depth_router_resolutions, reverse=True)}"
            )
        if invalid_scan_type_router_resolutions:
            raise ValueError(
                "scan_type_router_stages includes resolutions outside the current "
                f"encoder pyramid: {invalid_scan_type_router_resolutions}; "
                f"valid={sorted(auto_encoder_depth_router_resolutions, reverse=True)}"
            )
        if invalid_dsde_resolutions:
            raise ValueError(
                "dsde_stages includes resolutions outside the current encoder "
                f"pyramid: {invalid_dsde_resolutions}; "
                f"valid={sorted(auto_encoder_depth_router_resolutions, reverse=True)}"
            )
        if invalid_dsde_v2_resolutions:
            raise ValueError(
                "dsde_v2_stages includes resolutions outside the current encoder "
                f"pyramid: {invalid_dsde_v2_resolutions}; "
                f"valid={sorted(auto_encoder_depth_router_resolutions, reverse=True)}"
            )
        if invalid_dsde_v3_resolutions:
            raise ValueError(
                "dsde_v3_stages includes resolutions outside the current encoder "
                f"pyramid: {invalid_dsde_v3_resolutions}; "
                f"valid={sorted(auto_encoder_depth_router_resolutions, reverse=True)}"
            )
        if invalid_dsde_v4_resolutions:
            raise ValueError(
                "dsde_v4_stages includes resolutions outside the current encoder "
                f"pyramid: {invalid_dsde_v4_resolutions}; "
                f"valid={sorted(auto_encoder_depth_router_resolutions, reverse=True)}"
            )
        if invalid_dsde_v5_resolutions:
            raise ValueError(
                "dsde_v5_stages includes resolutions outside the current encoder "
                f"pyramid: {invalid_dsde_v5_resolutions}; "
                f"valid={sorted(auto_encoder_depth_router_resolutions, reverse=True)}"
            )
        if invalid_integrated_scan_context_resolutions:
            raise ValueError(
                "integrated_scan_context_stages includes resolutions outside the "
                "current encoder pyramid: "
                f"{invalid_integrated_scan_context_resolutions}; "
                f"valid={sorted(auto_encoder_depth_router_resolutions, reverse=True)}"
            )
        if self.use_integrated_scan_context_router_v1:
            if not self.use_dsde_v3_dynamics_router:
                raise ValueError(
                    "integrated scan-context routing v1 requires "
                    "use_dsde_v3_dynamics_router=true for scan-space execution."
                )
            missing_integrated_dsde = sorted(
                self.integrated_scan_context_stages - self.dsde_v3_stages
            )
            if missing_integrated_dsde:
                raise ValueError(
                    "integrated_scan_context_stages must be a subset of "
                    f"dsde_v3_stages, got missing DSDE_v3 stages: {missing_integrated_dsde}"
                )
        if self.use_dsde_router:
            dsde_conflicts = []
            if self.use_scan_type_router:
                dsde_conflicts.extend(
                    ("scan_type_router", resolution)
                    for resolution in sorted(self.dsde_stages & self.scan_type_router_stages)
                )
            if self.use_encoder_mamba_depth_router:
                dsde_conflicts.extend(
                    ("encoder_mamba_depth_router", resolution)
                    for resolution in sorted(
                        self.dsde_stages & self.encoder_mamba_depth_router_stages
                    )
                )
            if self.use_mamba_size_router:
                dsde_conflicts.extend(
                    ("mamba_size_router", resolution)
                    for resolution in sorted(self.dsde_stages & self.mamba_size_router_stages)
                )
            if dsde_conflicts:
                raise ValueError(
                    "DSDE replaces selected encoder Mamba blocks and cannot share "
                    f"stages with other encoder Mamba routers: {dsde_conflicts}"
                )
        if self.use_dsde_v2_delta_modulation:
            dsde_v2_conflicts = []
            if self.use_dsde_router:
                dsde_v2_conflicts.extend(
                    ("dsde_router", resolution)
                    for resolution in sorted(self.dsde_v2_stages & self.dsde_stages)
                )
            if self.use_scan_type_router:
                dsde_v2_conflicts.extend(
                    ("scan_type_router", resolution)
                    for resolution in sorted(
                        self.dsde_v2_stages & self.scan_type_router_stages
                    )
                )
            if self.use_encoder_mamba_depth_router:
                dsde_v2_conflicts.extend(
                    ("encoder_mamba_depth_router", resolution)
                    for resolution in sorted(
                        self.dsde_v2_stages
                        & self.encoder_mamba_depth_router_stages
                    )
                )
            if self.use_mamba_size_router:
                dsde_v2_conflicts.extend(
                    ("mamba_size_router", resolution)
                    for resolution in sorted(
                        self.dsde_v2_stages & self.mamba_size_router_stages
                    )
                )
            if dsde_v2_conflicts:
                raise ValueError(
                    "DSDE_v2 delta modulation is applied inside the base encoder "
                    "Mamba processor and cannot share stages with encoder Mamba "
                    f"routers: {dsde_v2_conflicts}"
                )
        if self.use_dsde_v3_dynamics_router:
            dsde_v3_conflicts = []
            if self.use_dsde_router:
                dsde_v3_conflicts.extend(
                    ("dsde_router", resolution)
                    for resolution in sorted(self.dsde_v3_stages & self.dsde_stages)
                )
            if self.use_dsde_v2_delta_modulation:
                dsde_v3_conflicts.extend(
                    ("dsde_v2_delta_modulation", resolution)
                    for resolution in sorted(
                        self.dsde_v3_stages & self.dsde_v2_stages
                    )
                )
            if self.use_scan_type_router:
                dsde_v3_conflicts.extend(
                    ("scan_type_router", resolution)
                    for resolution in sorted(
                        self.dsde_v3_stages & self.scan_type_router_stages
                    )
                )
            if self.use_encoder_mamba_depth_router:
                dsde_v3_conflicts.extend(
                    ("encoder_mamba_depth_router", resolution)
                    for resolution in sorted(
                        self.dsde_v3_stages
                        & self.encoder_mamba_depth_router_stages
                    )
                )
            if self.use_mamba_size_router:
                dsde_v3_conflicts.extend(
                    ("mamba_size_router", resolution)
                    for resolution in sorted(
                        self.dsde_v3_stages & self.mamba_size_router_stages
                    )
                )
            if dsde_v3_conflicts:
                raise ValueError(
                    "DSDE_v3 dynamics routing is applied inside the base encoder "
                    "Mamba processor and cannot share stages with encoder Mamba "
                    f"routers: {dsde_v3_conflicts}"
                )
        if self.use_dsde_v4_normalized_dynamics_router:
            dsde_v4_conflicts = []
            if self.use_dsde_router:
                dsde_v4_conflicts.extend(
                    ("dsde_router", resolution)
                    for resolution in sorted(self.dsde_v4_stages & self.dsde_stages)
                )
            if self.use_dsde_v2_delta_modulation:
                dsde_v4_conflicts.extend(
                    ("dsde_v2_delta_modulation", resolution)
                    for resolution in sorted(
                        self.dsde_v4_stages & self.dsde_v2_stages
                    )
                )
            if self.use_dsde_v3_dynamics_router:
                dsde_v4_conflicts.extend(
                    ("dsde_v3_dynamics_router", resolution)
                    for resolution in sorted(
                        self.dsde_v4_stages & self.dsde_v3_stages
                    )
                )
            if self.use_scan_type_router:
                dsde_v4_conflicts.extend(
                    ("scan_type_router", resolution)
                    for resolution in sorted(
                        self.dsde_v4_stages & self.scan_type_router_stages
                    )
                )
            if self.use_encoder_mamba_depth_router:
                dsde_v4_conflicts.extend(
                    ("encoder_mamba_depth_router", resolution)
                    for resolution in sorted(
                        self.dsde_v4_stages
                        & self.encoder_mamba_depth_router_stages
                    )
                )
            if self.use_mamba_size_router:
                dsde_v4_conflicts.extend(
                    ("mamba_size_router", resolution)
                    for resolution in sorted(
                        self.dsde_v4_stages & self.mamba_size_router_stages
                    )
                )
            if dsde_v4_conflicts:
                raise ValueError(
                    "DSDE_v4 normalized dynamics routing is applied inside the "
                    "base encoder Mamba processor and cannot share stages with "
                    f"encoder Mamba routers: {dsde_v4_conflicts}"
                )
        if self.use_dsde_v5_centered_dynamics_router:
            dsde_v5_conflicts = []
            if self.use_dsde_router:
                dsde_v5_conflicts.extend(
                    ("dsde_router", resolution)
                    for resolution in sorted(self.dsde_v5_stages & self.dsde_stages)
                )
            if self.use_dsde_v2_delta_modulation:
                dsde_v5_conflicts.extend(
                    ("dsde_v2_delta_modulation", resolution)
                    for resolution in sorted(
                        self.dsde_v5_stages & self.dsde_v2_stages
                    )
                )
            if self.use_dsde_v3_dynamics_router:
                dsde_v5_conflicts.extend(
                    ("dsde_v3_dynamics_router", resolution)
                    for resolution in sorted(
                        self.dsde_v5_stages & self.dsde_v3_stages
                    )
                )
            if self.use_dsde_v4_normalized_dynamics_router:
                dsde_v5_conflicts.extend(
                    ("dsde_v4_normalized_dynamics_router", resolution)
                    for resolution in sorted(
                        self.dsde_v5_stages & self.dsde_v4_stages
                    )
                )
            if self.use_scan_type_router:
                dsde_v5_conflicts.extend(
                    ("scan_type_router", resolution)
                    for resolution in sorted(
                        self.dsde_v5_stages & self.scan_type_router_stages
                    )
                )
            if self.use_encoder_mamba_depth_router:
                dsde_v5_conflicts.extend(
                    ("encoder_mamba_depth_router", resolution)
                    for resolution in sorted(
                        self.dsde_v5_stages
                        & self.encoder_mamba_depth_router_stages
                    )
                )
            if self.use_mamba_size_router:
                dsde_v5_conflicts.extend(
                    ("mamba_size_router", resolution)
                    for resolution in sorted(
                        self.dsde_v5_stages & self.mamba_size_router_stages
                    )
                )
            if dsde_v5_conflicts:
                raise ValueError(
                    "DSDE_v5 centered dynamics routing is applied inside the "
                    "base encoder Mamba processor and cannot share stages with "
                    f"encoder Mamba routers: {dsde_v5_conflicts}"
                )
        if self.use_scan_type_router:
            if not self.scan_type_router_experts:
                raise ValueError("scan_type_router_experts must not be empty")
            unsupported_scan_experts = [
                scan_type
                for scan_type in self.scan_type_router_experts
                if scan_type.startswith("parallelN") or scan_type == "fixed2x2"
            ]
            if unsupported_scan_experts:
                raise ValueError(
                    "scan_type_router currently excludes parallelN/fixed2x2 experts "
                    f"for sparse stage routing: {unsupported_scan_experts}"
                )
            if self.use_mamba_size_router:
                overlap = sorted(self.scan_type_router_stages & self.mamba_size_router_stages)
                if overlap:
                    raise ValueError(
                        "scan_type_router cannot share stages with mamba_size_router: "
                        f"{overlap}"
                    )
            if self.use_encoder_mamba_depth_router:
                overlap = sorted(
                    self.scan_type_router_stages
                    & self.encoder_mamba_depth_router_stages
                )
                if overlap:
                    raise ValueError(
                        "scan_type_router cannot share stages with "
                        f"encoder_mamba_depth_router: {overlap}"
                    )

        if is_auto_stage_spec(self.dynamic_bottleneck_candidate_spec):
            dynamic_bottleneck_candidates = list(self.routed_stage_resolutions)
        else:
            dynamic_bottleneck_candidates = parse_stage_resolution_spec(
                self.dynamic_bottleneck_candidate_spec
            )
        dynamic_bottleneck_candidates = [
            int(resolution) for resolution in dynamic_bottleneck_candidates
        ]
        invalid_dynamic_bottleneck_resolutions = sorted(
            set(dynamic_bottleneck_candidates) - valid_router_resolutions
        )
        if invalid_dynamic_bottleneck_resolutions:
            raise ValueError(
                "dynamic_bottleneck_candidate_stages includes resolutions outside "
                "the routed pyramid: "
                f"{invalid_dynamic_bottleneck_resolutions}; "
                f"valid={sorted(valid_router_resolutions, reverse=True)}"
            )
        if self.use_dynamic_bottleneck:
            if not dynamic_bottleneck_candidates:
                raise ValueError("dynamic bottleneck requires at least one candidate stage")
            if not (
                self.use_integrated_router_controller or self.use_factorized_top4_router
            ):
                raise ValueError(
                    "dynamic bottleneck requires a stage router; enable "
                    "use_integrated_router_controller or use_factorized_top4_router"
                )
            if self.decoder_anchor_resolution != self.fusion_anchor_resolution:
                raise ValueError(
                    "dynamic bottleneck requires decoder_anchor_resolution == "
                    "fusion_anchor_resolution so any selected stage can start the "
                    "same decoder chain; got "
                    f"{self.decoder_anchor_resolution} != {self.fusion_anchor_resolution}"
                )
            if min(dynamic_bottleneck_candidates) < self.fusion_anchor_resolution:
                raise ValueError(
                    "dynamic bottleneck candidates must be at or above "
                    "fusion_anchor_resolution; got "
                    f"{dynamic_bottleneck_candidates} with "
                    f"fusion_anchor_resolution={self.fusion_anchor_resolution}"
                )
        self.dynamic_bottleneck_candidates = sorted(
            set(dynamic_bottleneck_candidates), reverse=True
        )
        self.dynamic_bottleneck_candidates_ascending = sorted(
            self.dynamic_bottleneck_candidates
        )

        self.scan_type_router = None
        if self.use_scan_type_router:
            self.scan_type_router = StageConditionalScanTypeRouter(
                stage_resolutions=sorted(self.scan_type_router_stages, reverse=True),
                condition_dim=self.embed_dim,
                scan_types=self.scan_type_router_experts,
                hidden_dim=self.scan_type_router_hidden_dim,
                warmup_steps=self.scan_type_router_warmup_steps,
                transition_steps=self.scan_type_router_transition_steps,
                transition_top_k=self.scan_type_router_transition_top_k,
                exploration_prob=self.scan_type_router_exploration_prob,
                exploration_decay_steps=self.scan_type_router_exploration_decay_steps,
                temperature=self.scan_type_router_temperature,
                usage_floor=self.scan_type_router_usage_floor,
                balance_loss_weight=self.scan_type_router_balance_loss_weight,
                device=device,
                dtype=dtype,
            )

        self.integrated_scan_context_router_v1 = None
        if self.use_integrated_scan_context_router_v1:
            scan_expert_names = parse_csv_spec(self.dsde_v3_expert_names)
            if not scan_expert_names and self.integrated_scan_context_stages:
                first_resolution = sorted(self.integrated_scan_context_stages)[0]
                scan_expert_names = parse_csv_spec(
                    self._resolve_dsde_v3_expert_names(first_resolution)
                )
            if not scan_expert_names:
                scan_expert_names = list(StageSSMDynamicsRouter.default_expert_names)
            self.integrated_scan_context_router_v1 = (
                IntegratedScanContextRoutingV1Controller(
                    stage_resolutions=sorted(
                        self.integrated_scan_context_stages,
                        reverse=True,
                    ),
                    condition_dim=self.embed_dim,
                    scan_expert_count=len(scan_expert_names),
                    context_expert_count=3,
                    hidden_dim=self.integrated_scan_context_hidden_dim,
                    stage_emb_dim=self.integrated_scan_context_stage_emb_dim,
                    context_mode=self.integrated_scan_context_context_mode,
                    context_bias_scale=(
                        self.integrated_scan_context_context_bias_scale
                    ),
                    context_warmup_steps=(
                        self.integrated_scan_context_context_warmup_steps
                    ),
                    stage_role_prior_strength=(
                        self.integrated_scan_context_stage_role_prior_strength
                    ),
                    alignment_loss_weight=(
                        self.integrated_scan_context_alignment_loss_weight
                    ),
                    alignment_warmup_steps=(
                        self.integrated_scan_context_alignment_warmup_steps
                    ),
                    device=device,
                    dtype=dtype,
                )
            )

        self.highres_local_stem = MapConvResidualStack(
            embed_dim,
            depth=self.highres_local_conv_depth,
            device=device,
            dtype=dtype,
            conv_type=self.highres_local_conv_type,
        )
        self.highres_processor = self._build_stage_processor(
            self.patch_side_len, highres_stage_depth
        )

        self.downsamplers = nn.ModuleList()
        self.encoder_processors = nn.ModuleDict()
        for layout in self.hierarchy_stage_layout:
            out_resolution = layout["output_resolution"][0]
            if (
                self.downsample_conv_type == "phase_fold_mlp"
                and self.use_phase_fold_cmr
                and out_resolution in self.phase_fold_cmr_stages
            ):
                self.downsamplers.append(
                    PhaseFoldCMRDownsample2d(
                        embed_dim,
                        embed_dim,
                        stride=layout["stride"],
                        use_premix=self.downsample_use_premix,
                        premix_depth=self.downsample_premix_depth,
                        premix_conv_type="separable",
                        condition_dim=self.embed_dim,
                        hidden_multipliers=self.phase_fold_cmr_hidden_multipliers,
                        routing_mode=self.phase_fold_cmr_routing_mode,
                        temperature=self.phase_fold_cmr_temperature,
                        balance_loss_weight=self.phase_fold_cmr_balance_loss_weight,
                        logit_l2_weight=self.phase_fold_cmr_logit_l2_weight,
                        expert_names=self.phase_fold_cmr_expert_names,
                        use_feature_stats=self.phase_fold_cmr_use_feature_stats,
                        warmup_steps=self.phase_fold_cmr_warmup_steps,
                        expert_conv_depths=self.phase_fold_cmr_expert_conv_depths,
                        expert_conv_type=self.phase_fold_cmr_expert_conv_type,
                        device=device,
                        dtype=dtype,
                    )
                )
            elif self.downsample_conv_type == "phase_fold_mlp":
                self.downsamplers.append(
                    PhaseFoldMLPDownsample2d(
                        embed_dim,
                        embed_dim,
                        stride=layout["stride"],
                        use_premix=self.downsample_use_premix,
                        premix_depth=self.downsample_premix_depth,
                        premix_conv_type="separable",
                        device=device,
                        dtype=dtype,
                    )
                )
            elif self.use_compression_router and out_resolution in self.compression_router_stages:
                self.downsamplers.append(
                    RoutedCompressionDownsample2d(
                        embed_dim,
                        stride=layout["stride"],
                        use_premix=self.downsample_use_premix,
                        premix_depth=self.downsample_premix_depth,
                        conv_type=self.downsample_conv_type,
                        condition_dim=self.embed_dim,
                        device=device,
                        dtype=dtype,
                    )
                )
            else:
                self.downsamplers.append(
                    LearnedDownsample2d(
                        embed_dim,
                        embed_dim,
                        stride=layout["stride"],
                        use_premix=self.downsample_use_premix,
                        premix_depth=self.downsample_premix_depth,
                        conv_type=self.downsample_conv_type,
                        device=device,
                        dtype=dtype,
                    )
                )
            if out_resolution > self.fusion_anchor_resolution:
                self.encoder_processors[str(out_resolution)] = self._build_stage_processor(
                    out_resolution, hierarchy_stage_depth
                )

        self.integrated_router_controller = None
        self.stage_contribution_router = None
        if self.use_integrated_router_controller:
            self.integrated_router_controller = IntegratedHierarchicalRoutingController(
                self.routed_stage_resolutions,
                condition_dim=self.embed_dim,
                feature_dim=embed_dim,
                top_k=self.integrated_controller_stage_top_k,
                hidden_dim=self.integrated_controller_hidden_dim,
                use_channel_gate=self.integrated_controller_use_channel_gate,
                channel_gate_scale=self.integrated_controller_channel_gate_scale,
                stage_select_mode=self.integrated_controller_stage_select_mode,
                stage_select_threshold=(
                    self.integrated_controller_stage_select_threshold
                ),
                stage_select_threshold_margin=(
                    self.integrated_controller_stage_select_threshold_margin
                ),
                stage_select_warmup_steps=(
                    self.integrated_controller_stage_select_warmup_steps
                ),
                stage_select_warmup_min_selected=(
                    self.integrated_controller_stage_select_warmup_min_selected
                ),
                stage_select_warmup_threshold_margin=(
                    self.integrated_controller_stage_select_warmup_threshold_margin
                ),
                stage_min_selected=self.integrated_controller_stage_min_selected,
                stage_balance_mode=self.integrated_controller_stage_balance_mode,
                stage_use_scale_prior_context=(
                    self.integrated_controller_stage_use_scale_prior_context
                ),
                device=device,
                dtype=dtype,
            )
        elif self.use_factorized_top4_router:
            self.stage_contribution_router = StageContributionRouter(
                self.routed_stage_resolutions,
                condition_dim=self.embed_dim,
                feature_dim=embed_dim,
                top_k=self.stage_router_top_k,
                weight_floor=self.stage_router_weight_floor,
                max_weight=self.stage_router_max_weight,
                weight_mode=self.stage_router_weight_mode,
                device=device,
                dtype=dtype,
            )

        self.bottleneck_processor = self._build_stage_processor(
            self.fusion_anchor_resolution, bottleneck_stage_depth
        )

        selected_skip_resolutions = set(self.fusion_selected_stages) | {self.patch_side_len}
        if self.use_dynamic_bottleneck:
            selected_skip_resolutions.update(self.dynamic_bottleneck_candidates)
        required_skip_resolutions = set(selected_skip_resolutions)
        if self.decoder_anchor_resolution > self.fusion_anchor_resolution:
            required_skip_resolutions.add(self.decoder_anchor_resolution)
        valid_skip_resolutions = {self.patch_side_len}
        valid_skip_resolutions.update(
            layout["output_resolution"][0]
            for layout in self.hierarchy_stage_layout
            if layout["output_resolution"][0] >= self.fusion_anchor_resolution
        )
        invalid_skip_resolutions = sorted(required_skip_resolutions - valid_skip_resolutions)
        if invalid_skip_resolutions:
            raise ValueError(
                "fusion_selected_stages includes resolutions that do not exist in the "
                f"hybrid pyramid: {invalid_skip_resolutions}; valid={sorted(valid_skip_resolutions)}"
            )
        invalid_stage_depth_resolutions = sorted(
            set(self.fusion_stage_depth_overrides) - required_skip_resolutions
        )
        if invalid_stage_depth_resolutions:
            raise ValueError(
                "fusion_stage_depth_overrides includes resolutions that are not used by the "
                f"decoder: {invalid_stage_depth_resolutions}; "
                f"valid={sorted(required_skip_resolutions)}"
            )
        invalid_stage_dim_resolutions = sorted(
            set(self.fusion_stage_dim_overrides) - required_skip_resolutions
        )
        if invalid_stage_dim_resolutions:
            raise ValueError(
                "fusion_stage_dim_overrides includes resolutions that are not used by the "
                f"decoder: {invalid_stage_dim_resolutions}; "
                f"valid={sorted(required_skip_resolutions)}"
            )
        invalid_channel_gate_stages = sorted(
            self.fusion_channel_gate_stages - required_skip_resolutions
        )
        if invalid_channel_gate_stages:
            raise ValueError(
                "fusion_channel_gate_stages includes resolutions that are not used by the "
                f"decoder: {invalid_channel_gate_stages}; "
                f"valid={sorted(required_skip_resolutions)}"
            )
        self.fusion_selected_stages = sorted(selected_skip_resolutions, reverse=True)
        self.required_skip_resolutions = sorted(required_skip_resolutions, reverse=True)

        self.decoder_stage_resolutions = sorted(
            [
                resolution
                for resolution in valid_skip_resolutions
                if resolution > self.decoder_anchor_resolution
            ]
        )
        self.decoder_stage_depths = {
            resolution: self.fusion_stage_depth_overrides.get(
                resolution, self.fusion_block_depth
            )
            for resolution in self.decoder_stage_resolutions
        }
        self.decoder_stage_dims = {
            self.decoder_anchor_resolution: self.fusion_stage_dim_overrides.get(
                self.decoder_anchor_resolution, fusion_stage_dim
            )
        }
        self.decoder_stage_input_dims = {}
        previous_dim = self.decoder_stage_dims[self.decoder_anchor_resolution]
        for resolution in self.decoder_stage_resolutions:
            self.decoder_stage_input_dims[resolution] = previous_dim
            stage_dim = self.fusion_stage_dim_overrides.get(resolution, fusion_stage_dim)
            self.decoder_stage_dims[resolution] = stage_dim
            previous_dim = stage_dim
        self.final_decoder_dim = previous_dim
        self.aux_4x4_context_adapter = None
        if self.use_aux_4x4_context:
            aux_4x4_target_dim = (
                self.decoder_stage_dims[self.decoder_anchor_resolution]
                if self.aux_4x4_inject_target == "decoder_anchor"
                else self.final_decoder_dim
            )
            self.aux_4x4_context_adapter = Aux4x4DecoderContextAdapter(
                context_dim=embed_dim,
                target_dim=aux_4x4_target_dim,
                context_resolution=self.aux_4x4_context_resolution,
                target_resolution=self.aux_4x4_target_resolution,
                condition_dim=self.embed_dim,
                prepool_depth=self.aux_4x4_prepool_depth,
                context_depth=self.aux_4x4_context_depth,
                fusion_depth=self.aux_4x4_fusion_depth,
                conv_type=self.aux_4x4_conv_type,
                upsample_mode=self.aux_4x4_upsample_mode,
                use_timestep_gate=self.aux_4x4_use_timestep_gate,
                residual_scale_multiplier=self.aux_4x4_residual_scale_multiplier,
                device=device,
                dtype=dtype,
            )

        self.anchor_builder_stage_depth = self.fusion_stage_depth_overrides.get(
            self.decoder_anchor_resolution, self.anchor_builder_depth
        )
        self.bottleneck_proj = (
            nn.Identity()
            if self.decoder_stage_dims[self.decoder_anchor_resolution] == embed_dim
            else nn.Linear(
                embed_dim,
                self.decoder_stage_dims[self.decoder_anchor_resolution],
                device=device,
                dtype=dtype,
            )
        )
        self.decoder_anchor_condition_proj = None
        self.decoder_anchor_text_proj = None
        self.decoder_anchor_pre_mamba_blocks = None
        self.decoder_anchor_processor = None
        self.decoder_anchor_post_mamba_blocks = None
        if has_text and self.decoder_anchor_resolution == self.fusion_anchor_resolution:
            decoder_anchor_dim = self.decoder_stage_dims[self.decoder_anchor_resolution]
            self.decoder_anchor_condition_proj = (
                nn.Identity()
                if self.embed_dim == decoder_anchor_dim
                else nn.Linear(
                    self.embed_dim, decoder_anchor_dim, device=device, dtype=dtype
                )
            )
            self.decoder_anchor_text_proj = (
                nn.Identity()
                if d_context == decoder_anchor_dim
                else nn.Linear(d_context, decoder_anchor_dim, device=device, dtype=dtype)
            )
            self.decoder_anchor_pre_mamba_blocks = MapConvResidualStack(
                decoder_anchor_dim,
                depth=self.fusion_pre_mamba_conv_depth,
                device=device,
                dtype=dtype,
            )
            if self.use_mamba_size_router and (
                self.decoder_anchor_resolution in self.mamba_size_router_stages
            ):
                self.decoder_anchor_processor = RoutedMambaSizeProcessor(
                    dim=decoder_anchor_dim,
                    resolution=self.decoder_anchor_resolution,
                    preset_specs=self._resolve_fusion_mamba_size_presets(
                        self.decoder_anchor_resolution
                    ),
                    has_text=has_text,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    drop_path_rate=0.0,
                    scan_type=scan_type,
                    processor_scan_type=self._resolve_stage_scan_type(
                        self.decoder_anchor_resolution
                    ),
                    processor_window_size=self._resolve_local_window_size(
                        self.decoder_anchor_resolution
                    ),
                    processor_shift_size=self._resolve_local_shift_size(
                        self.decoder_anchor_resolution
                    ),
                    router_top_k=self.mamba_size_router_top_k,
                    router_weight_mode=self.mamba_size_router_weight_mode,
                    use_jit=use_jit,
                    use_checkpoint=use_checkpoint,
                    device=device,
                    dtype=dtype,
                )
            else:
                decoder_anchor_processor_cls = (
                    MapWindowMambaResidualProcessor
                    if self._resolve_local_window_size(self.decoder_anchor_resolution) > 0
                    else MapMambaResidualProcessor
                )
                decoder_anchor_processor_kwargs = dict(
                    dim=decoder_anchor_dim,
                    depth=self.anchor_builder_stage_depth,
                    resolution=self.decoder_anchor_resolution,
                    has_text=has_text,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    drop_path_values=torch.linspace(
                        0, 0.0, self.anchor_builder_stage_depth
                    ).tolist(),
                    scan_type=self._resolve_stage_scan_type(
                        self.decoder_anchor_resolution
                    ),
                    use_jit=use_jit,
                    use_checkpoint=use_checkpoint,
                    device=device,
                    dtype=dtype,
                )
                if decoder_anchor_processor_cls is MapWindowMambaResidualProcessor:
                    decoder_anchor_processor_kwargs.update(
                        window_size=self._resolve_local_window_size(
                            self.decoder_anchor_resolution
                        ),
                        shift_size=self._resolve_local_shift_size(
                            self.decoder_anchor_resolution
                        ),
                    )
                self.decoder_anchor_processor = decoder_anchor_processor_cls(
                    **decoder_anchor_processor_kwargs
                )
            self.decoder_anchor_post_mamba_blocks = MapConvResidualStack(
                decoder_anchor_dim,
                depth=self.fusion_post_mamba_conv_depth,
                device=device,
                dtype=dtype,
            )
        self.anchor_builder = None
        if self.decoder_anchor_resolution > self.fusion_anchor_resolution:
            self.anchor_builder = DecoderFusionStage(
                resolution=self.decoder_anchor_resolution,
                input_dim=self.decoder_stage_dims[self.decoder_anchor_resolution],
                output_dim=self.decoder_stage_dims[self.decoder_anchor_resolution],
                skip_dim=embed_dim,
                stage_depth=self.anchor_builder_stage_depth,
                fusion_conv_depth=self.fusion_conv_depth,
                pre_conv_depth=self.fusion_pre_mamba_conv_depth,
                post_conv_depth=self.fusion_post_mamba_conv_depth,
                fusion_mode=fusion_mode,
                gate_type=fusion_gate_type,
                use_channel_gate=self.decoder_anchor_resolution in self.fusion_channel_gate_stages,
                use_spatial_gate=self.fusion_use_spatial_gate,
                pos_embed_type=fusion_pos_embed_type,
                condition_dim=self.embed_dim,
                text_dim=d_context if has_text else None,
                has_text=has_text,
                ssm_cfg=ssm_cfg,
                norm_epsilon=norm_epsilon,
                rms_norm=rms_norm,
                residual_in_fp32=residual_in_fp32,
                fused_add_norm=fused_add_norm,
                scan_type=scan_type,
                processor_scan_type=self._resolve_stage_scan_type(
                    self.decoder_anchor_resolution
                ),
                processor_window_size=self._resolve_local_window_size(
                    self.decoder_anchor_resolution
                ),
                processor_shift_size=self._resolve_local_shift_size(
                    self.decoder_anchor_resolution
                ),
                use_mamba_size_router=(
                    self.use_mamba_size_router
                    and self.decoder_anchor_resolution in self.mamba_size_router_stages
                ),
                mamba_size_presets=self._resolve_fusion_mamba_size_presets(
                    self.decoder_anchor_resolution
                ),
                mamba_size_router_top_k=self.mamba_size_router_top_k,
                mamba_size_router_weight_mode=self.mamba_size_router_weight_mode,
                use_jit=use_jit,
                use_checkpoint=use_checkpoint,
                device=device,
                dtype=dtype,
            )
        self.decoder_stages = nn.ModuleList(
            [
                DecoderFusionStage(
                    resolution=resolution,
                    input_dim=self.decoder_stage_input_dims[resolution],
                    output_dim=self.decoder_stage_dims[resolution],
                    skip_dim=embed_dim,
                    stage_depth=self.decoder_stage_depths[resolution],
                    fusion_conv_depth=self.fusion_conv_depth,
                    pre_conv_depth=self.fusion_pre_mamba_conv_depth,
                    post_conv_depth=self.fusion_post_mamba_conv_depth,
                    fusion_mode=fusion_mode,
                    gate_type=fusion_gate_type,
                    use_channel_gate=resolution in self.fusion_channel_gate_stages,
                    use_spatial_gate=self.fusion_use_spatial_gate,
                    pos_embed_type=fusion_pos_embed_type,
                    condition_dim=self.embed_dim,
                    text_dim=d_context if has_text else None,
                    has_text=has_text,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    scan_type=scan_type,
                    processor_scan_type=self._resolve_stage_scan_type(resolution),
                    processor_window_size=self._resolve_local_window_size(resolution),
                    processor_shift_size=self._resolve_local_shift_size(resolution),
                    use_mamba_size_router=(
                        self.use_mamba_size_router
                        and resolution in self.mamba_size_router_stages
                    ),
                    mamba_size_presets=self._resolve_fusion_mamba_size_presets(
                        resolution
                    ),
                    mamba_size_router_top_k=self.mamba_size_router_top_k,
                    mamba_size_router_weight_mode=self.mamba_size_router_weight_mode,
                    use_jit=use_jit,
                    use_checkpoint=use_checkpoint,
                    device=device,
                    dtype=dtype,
                )
                for resolution in self.decoder_stage_resolutions
            ]
        )
        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
            self.final_decoder_dim, eps=norm_epsilon, **self.factory_kwargs
        )
        self.prediction_head = MapPredictionHead(
            hidden_size=self.final_decoder_dim,
            patch_size=patch_size,
            out_channels=self.out_channels,
            prediction_head_type=fusion_prediction_head_type,
            conv_block_depth=self.prediction_head_conv_depth,
            conv_type=self.prediction_head_conv_type,
            device=device,
            dtype=dtype,
        )
        self.final_skip_refiner = None
        if self.final_skip_refiner_depth > 0:
            self.final_skip_refiner = FinalSkipRefiner(
                resolution=self.patch_side_len,
                decoder_dim=self.final_decoder_dim,
                skip_dim=embed_dim,
                condition_dim=self.embed_dim,
                refinement_depth=self.final_skip_refiner_depth,
                refinement_conv_type=self.final_skip_refiner_conv_type,
                use_channel_gate=self.final_skip_refiner_use_channel_gate,
                use_spatial_gate=self.final_skip_refiner_use_spatial_gate,
                device=device,
                dtype=dtype,
            )

        self.initialize_weights()

    def _resolve_stage_scan_type(self, resolution):
        return self.stage_scan_type_overrides.get(resolution, self.scan_type)

    def _resolve_local_window_size(self, resolution):
        if resolution not in self.local_mamba_stage_resolutions:
            return 0
        window_size = self.local_mamba_window_size_overrides.get(
            resolution, min(8, int(resolution))
        )
        if window_size > resolution:
            raise ValueError(
                "local mamba window size must not exceed the stage resolution, "
                f"got {window_size} > {resolution}"
            )
        return int(window_size)

    def _resolve_local_shift_size(self, resolution):
        if resolution not in self.local_mamba_shift_resolutions:
            return 0
        window_size = self._resolve_local_window_size(resolution)
        if window_size <= 1:
            return 0
        return max(1, window_size // 2)

    def _resolve_encoder_mamba_size_presets(self, resolution):
        return self.encoder_mamba_size_preset_overrides.get(
            int(resolution), self.encoder_mamba_size_presets
        )

    def _resolve_fusion_mamba_size_presets(self, resolution):
        return self.fusion_mamba_size_preset_overrides.get(
            int(resolution), self.fusion_mamba_size_presets
        )

    def _resolve_dsde_v3_expert_delta_offsets(self, resolution):
        return self.dsde_v3_stage_delta_offset_overrides.get(
            int(resolution), self.dsde_v3_expert_delta_offsets
        )

    def _resolve_dsde_v3_expert_b_scales(self, resolution):
        return self.dsde_v3_stage_b_scale_overrides.get(
            int(resolution), self.dsde_v3_expert_b_scales
        )

    def _resolve_dsde_v3_expert_c_scales(self, resolution):
        return self.dsde_v3_stage_c_scale_overrides.get(
            int(resolution), self.dsde_v3_expert_c_scales
        )

    def _resolve_dsde_v3_expert_names(self, resolution):
        return self.dsde_v3_stage_expert_name_overrides.get(
            int(resolution), self.dsde_v3_expert_names
        )

    def _build_stage_processor(self, resolution, depth):
        processor_scan_type = self._resolve_stage_scan_type(resolution)
        window_size = self._resolve_local_window_size(resolution)
        shift_size = self._resolve_local_shift_size(resolution)
        if (
            self.use_scan_type_router
            and int(resolution) in self.scan_type_router_stages
        ):
            return SparseScanTypeRoutedMambaProcessor(
                dim=self.embed_dim,
                depth=depth,
                resolution=resolution,
                scan_types=self.scan_type_router_experts,
                window_size=window_size,
                shift_size=shift_size,
                has_text=self.has_text,
                ssm_cfg=self.ssm_cfg,
                norm_epsilon=self.norm_epsilon,
                rms_norm=self.rms_norm,
                residual_in_fp32=self.residual_in_fp32,
                fused_add_norm=self.fused_add_norm,
                drop_path_values=torch.linspace(0, self.drop_path_rate, depth).tolist(),
                use_jit=self.use_jit,
                use_checkpoint=self.use_checkpoint,
                device=self.factory_kwargs["device"],
                dtype=self.factory_kwargs["dtype"],
            )
        if (
            self.use_encoder_mamba_depth_router
            and int(resolution) in self.encoder_mamba_depth_router_stages
        ):
            if self.use_encoder_mamba_depth_router_v4:
                router_resolutions = (
                    self.encoder_mamba_depth_router_stages
                    if self.encoder_mamba_depth_router_stages
                    else {int(resolution)}
                )
                return FullIndependentGuidedOrdinalMambaDepthProcessor(
                    router_min_resolution=min(router_resolutions),
                    router_max_resolution=max(router_resolutions),
                    prior_alpha=self.encoder_mamba_depth_router_v3_prior_alpha,
                    prior_alpha_end=self.encoder_mamba_depth_router_v3_prior_alpha_end,
                    prior_decay_steps=(
                        self.encoder_mamba_depth_router_v3_prior_decay_steps
                    ),
                    prior_temperature=(
                        self.encoder_mamba_depth_router_v3_prior_temperature
                    ),
                    logit_limit=self.encoder_mamba_depth_router_v3_logit_limit,
                    route_loss_weight=(
                        self.encoder_mamba_depth_router_v3_route_loss_weight
                    ),
                    depth_loss_weight=(
                        self.encoder_mamba_depth_router_v3_depth_loss_weight
                    ),
                    logit_l2_weight=(
                        self.encoder_mamba_depth_router_v3_logit_l2_weight
                    ),
                    balance_loss_weight=(
                        self.encoder_mamba_depth_router_v4_balance_loss_weight
                    ),
                    dim=self.embed_dim,
                    resolution=resolution,
                    base_depth=depth,
                    condition_dim=self.embed_dim,
                    router_hidden_dim=self.encoder_mamba_depth_router_v2_hidden_dim,
                    channel_residual_scale=(
                        self.encoder_mamba_depth_router_v2_channel_residual_scale
                    ),
                    warmup_steps=self.encoder_mamba_depth_router_v2_warmup_steps,
                    exploration_prob=(
                        self.encoder_mamba_depth_router_v2_exploration_prob
                    ),
                    exploration_decay_steps=(
                        self.encoder_mamba_depth_router_v2_exploration_decay_steps
                    ),
                    has_text=self.has_text,
                    ssm_cfg=self.ssm_cfg,
                    norm_epsilon=self.norm_epsilon,
                    rms_norm=self.rms_norm,
                    residual_in_fp32=self.residual_in_fp32,
                    fused_add_norm=self.fused_add_norm,
                    drop_path_rate=self.drop_path_rate,
                    scan_type=self.scan_type,
                    processor_scan_type=processor_scan_type,
                    processor_window_size=window_size,
                    processor_shift_size=shift_size,
                    use_jit=self.use_jit,
                    use_prefix_efficient_depth_router=False,
                    use_checkpoint=self.use_checkpoint,
                    device=self.factory_kwargs["device"],
                    dtype=self.factory_kwargs["dtype"],
                )
            if self.use_encoder_mamba_depth_router_v3:
                router_resolutions = (
                    self.encoder_mamba_depth_router_stages
                    if self.encoder_mamba_depth_router_stages
                    else {int(resolution)}
                )
                return GuidedOrdinalRoutedEncoderMambaDepthProcessor(
                    router_min_resolution=min(router_resolutions),
                    router_max_resolution=max(router_resolutions),
                    prior_alpha=self.encoder_mamba_depth_router_v3_prior_alpha,
                    prior_alpha_end=self.encoder_mamba_depth_router_v3_prior_alpha_end,
                    prior_decay_steps=(
                        self.encoder_mamba_depth_router_v3_prior_decay_steps
                    ),
                    prior_temperature=(
                        self.encoder_mamba_depth_router_v3_prior_temperature
                    ),
                    logit_limit=self.encoder_mamba_depth_router_v3_logit_limit,
                    route_loss_weight=(
                        self.encoder_mamba_depth_router_v3_route_loss_weight
                    ),
                    depth_loss_weight=(
                        self.encoder_mamba_depth_router_v3_depth_loss_weight
                    ),
                    logit_l2_weight=(
                        self.encoder_mamba_depth_router_v3_logit_l2_weight
                    ),
                    dim=self.embed_dim,
                    resolution=resolution,
                    base_depth=depth,
                    condition_dim=self.embed_dim,
                    router_hidden_dim=self.encoder_mamba_depth_router_v2_hidden_dim,
                    channel_residual_scale=(
                        self.encoder_mamba_depth_router_v2_channel_residual_scale
                    ),
                    warmup_steps=self.encoder_mamba_depth_router_v2_warmup_steps,
                    exploration_prob=(
                        self.encoder_mamba_depth_router_v2_exploration_prob
                    ),
                    exploration_decay_steps=(
                        self.encoder_mamba_depth_router_v2_exploration_decay_steps
                    ),
                    has_text=self.has_text,
                    ssm_cfg=self.ssm_cfg,
                    norm_epsilon=self.norm_epsilon,
                    rms_norm=self.rms_norm,
                    residual_in_fp32=self.residual_in_fp32,
                    fused_add_norm=self.fused_add_norm,
                    drop_path_rate=self.drop_path_rate,
                    scan_type=self.scan_type,
                    processor_scan_type=processor_scan_type,
                    processor_window_size=window_size,
                    processor_shift_size=shift_size,
                    use_jit=self.use_jit,
                    use_prefix_efficient_depth_router=(
                        self.use_encoder_mamba_depth_router_prefix_efficient
                    ),
                    use_checkpoint=self.use_checkpoint,
                    device=self.factory_kwargs["device"],
                    dtype=self.factory_kwargs["dtype"],
                )
            if self.use_encoder_mamba_depth_router_v2:
                return OrdinalRoutedEncoderMambaDepthProcessor(
                    dim=self.embed_dim,
                    resolution=resolution,
                    base_depth=depth,
                    condition_dim=self.embed_dim,
                    router_hidden_dim=self.encoder_mamba_depth_router_v2_hidden_dim,
                    channel_residual_scale=(
                        self.encoder_mamba_depth_router_v2_channel_residual_scale
                    ),
                    warmup_steps=self.encoder_mamba_depth_router_v2_warmup_steps,
                    exploration_prob=(
                        self.encoder_mamba_depth_router_v2_exploration_prob
                    ),
                    exploration_decay_steps=(
                        self.encoder_mamba_depth_router_v2_exploration_decay_steps
                    ),
                    has_text=self.has_text,
                    ssm_cfg=self.ssm_cfg,
                    norm_epsilon=self.norm_epsilon,
                    rms_norm=self.rms_norm,
                    residual_in_fp32=self.residual_in_fp32,
                    fused_add_norm=self.fused_add_norm,
                    drop_path_rate=self.drop_path_rate,
                    scan_type=self.scan_type,
                    processor_scan_type=processor_scan_type,
                    processor_window_size=window_size,
                    processor_shift_size=shift_size,
                    use_jit=self.use_jit,
                    use_prefix_efficient_depth_router=(
                        self.use_encoder_mamba_depth_router_prefix_efficient
                    ),
                    use_checkpoint=self.use_checkpoint,
                    device=self.factory_kwargs["device"],
                    dtype=self.factory_kwargs["dtype"],
                )
            return RoutedEncoderMambaDepthProcessor(
                dim=self.embed_dim,
                resolution=resolution,
                base_depth=depth,
                has_text=self.has_text,
                ssm_cfg=self.ssm_cfg,
                norm_epsilon=self.norm_epsilon,
                rms_norm=self.rms_norm,
                residual_in_fp32=self.residual_in_fp32,
                fused_add_norm=self.fused_add_norm,
                drop_path_rate=self.drop_path_rate,
                scan_type=self.scan_type,
                processor_scan_type=processor_scan_type,
                processor_window_size=window_size,
                processor_shift_size=shift_size,
                router_top_k=self.encoder_mamba_depth_router_top_k,
                use_jit=self.use_jit,
                use_prefix_efficient_depth_router=(
                    self.use_encoder_mamba_depth_router_prefix_efficient
                ),
                use_checkpoint=self.use_checkpoint,
                device=self.factory_kwargs["device"],
                dtype=self.factory_kwargs["dtype"],
            )
        if self.use_mamba_size_router and int(resolution) in self.mamba_size_router_stages:
            return RoutedMambaSizeProcessor(
                dim=self.embed_dim,
                resolution=resolution,
                preset_specs=self._resolve_encoder_mamba_size_presets(resolution),
                has_text=self.has_text,
                ssm_cfg=self.ssm_cfg,
                norm_epsilon=self.norm_epsilon,
                rms_norm=self.rms_norm,
                residual_in_fp32=self.residual_in_fp32,
                fused_add_norm=self.fused_add_norm,
                drop_path_rate=self.drop_path_rate,
                scan_type=self.scan_type,
                processor_scan_type=processor_scan_type,
                processor_window_size=window_size,
                processor_shift_size=shift_size,
                router_top_k=self.mamba_size_router_top_k,
                router_weight_mode=self.mamba_size_router_weight_mode,
                use_jit=self.use_jit,
                use_checkpoint=self.use_checkpoint,
                device=self.factory_kwargs["device"],
                dtype=self.factory_kwargs["dtype"],
            )
        processor_cls = (
            MapWindowMambaResidualProcessor
            if window_size > 0
            else MapMambaResidualProcessor
        )
        processor_kwargs = dict(
            dim=self.embed_dim,
            depth=depth,
            resolution=resolution,
            has_text=self.has_text,
            ssm_cfg=self.ssm_cfg,
            norm_epsilon=self.norm_epsilon,
            rms_norm=self.rms_norm,
            residual_in_fp32=self.residual_in_fp32,
            fused_add_norm=self.fused_add_norm,
            drop_path_values=torch.linspace(0, self.drop_path_rate, depth).tolist(),
            scan_type=processor_scan_type,
            use_jit=self.use_jit,
            use_checkpoint=self.use_checkpoint,
            device=self.factory_kwargs["device"],
            dtype=self.factory_kwargs["dtype"],
            use_dsde_router=(
                self.use_dsde_router and int(resolution) in self.dsde_stages
            ),
            dsde_num_blocks=self.dsde_num_blocks_by_resolution.get(
                int(resolution), 0
            ),
            dsde_gamma=self.dsde_gamma,
            dsde_stage_emb_dim=self.dsde_stage_emb_dim,
            dsde_warmup_steps=self.dsde_warmup_steps,
            dsde_balance_loss_weight=self.dsde_balance_loss_weight,
            dsde_random_experts=self.dsde_random_experts,
            dsde_sparse_execute=self.dsde_sparse_execute,
            use_dsde_v2_delta_modulation=(
                self.use_dsde_v2_delta_modulation
                and int(resolution) in self.dsde_v2_stages
            ),
            dsde_v2_gamma=self.dsde_v2_gamma,
            dsde_v2_warmup_steps=self.dsde_v2_warmup_steps,
            dsde_v2_stage_emb_dim=self.dsde_v2_stage_emb_dim,
            use_dsde_v3_dynamics_router=(
                self.use_dsde_v3_dynamics_router
                and int(resolution) in self.dsde_v3_stages
            ),
            dsde_v3_warmup_steps=self.dsde_v3_warmup_steps,
            dsde_v3_warmup_mode=self.dsde_v3_warmup_mode,
            dsde_v3_stage_emb_dim=self.dsde_v3_stage_emb_dim,
            dsde_v3_balance_loss_weight=self.dsde_v3_balance_loss_weight,
            dsde_v3_delta_residual_gamma=self.dsde_v3_delta_residual_gamma,
            dsde_v3_bc_residual_scale=self.dsde_v3_bc_residual_scale,
            dsde_v3_expert_delta_offsets=(
                self._resolve_dsde_v3_expert_delta_offsets(resolution)
            ),
            dsde_v3_expert_b_scales=self._resolve_dsde_v3_expert_b_scales(
                resolution
            ),
            dsde_v3_expert_c_scales=self._resolve_dsde_v3_expert_c_scales(
                resolution
            ),
            dsde_v3_expert_names=self._resolve_dsde_v3_expert_names(resolution),
            use_dsde_v4_normalized_dynamics_router=(
                self.use_dsde_v4_normalized_dynamics_router
                and int(resolution) in self.dsde_v4_stages
            ),
            dsde_v4_warmup_steps=self.dsde_v4_warmup_steps,
            dsde_v4_warmup_mode=self.dsde_v4_warmup_mode,
            dsde_v4_stage_emb_dim=self.dsde_v4_stage_emb_dim,
            dsde_v4_balance_loss_weight=self.dsde_v4_balance_loss_weight,
            dsde_v4_max_delta=self.dsde_v4_max_delta,
            dsde_v4_max_bc_offset=self.dsde_v4_max_bc_offset,
            dsde_v4_delta_scale_init=self.dsde_v4_delta_scale_init,
            dsde_v4_bc_scale_init=self.dsde_v4_bc_scale_init,
            dsde_v4_time_scale_strength=self.dsde_v4_time_scale_strength,
            dsde_v4_load_bias_strength=self.dsde_v4_load_bias_strength,
            dsde_v4_load_bias_ema=self.dsde_v4_load_bias_ema,
            dsde_v4_expert_directions=self.dsde_v4_expert_directions,
            dsde_v4_expert_names=self.dsde_v4_expert_names,
            use_dsde_v5_centered_dynamics_router=(
                self.use_dsde_v5_centered_dynamics_router
                and int(resolution) in self.dsde_v5_stages
            ),
            dsde_v5_warmup_steps=self.dsde_v5_warmup_steps,
            dsde_v5_warmup_mode=self.dsde_v5_warmup_mode,
            dsde_v5_stage_emb_dim=self.dsde_v5_stage_emb_dim,
            dsde_v5_balance_loss_weight=self.dsde_v5_balance_loss_weight,
            dsde_v5_max_delta_center=self.dsde_v5_max_delta_center,
            dsde_v5_max_delta_width=self.dsde_v5_max_delta_width,
            dsde_v5_max_bc_center=self.dsde_v5_max_bc_center,
            dsde_v5_max_bc_width=self.dsde_v5_max_bc_width,
            dsde_v5_width_scale_init=self.dsde_v5_width_scale_init,
            dsde_v5_time_scale_strength=self.dsde_v5_time_scale_strength,
            dsde_v5_load_bias_strength=self.dsde_v5_load_bias_strength,
            dsde_v5_load_bias_ema=self.dsde_v5_load_bias_ema,
            dsde_v5_expert_anchors=self.dsde_v5_expert_anchors,
            dsde_v5_expert_names=self.dsde_v5_expert_names,
        )
        if processor_cls is MapWindowMambaResidualProcessor:
            processor_kwargs.update(window_size=window_size, shift_size=shift_size)
        return processor_cls(**processor_kwargs)

    def initialize_weights(self):
        if self.use_pe == 1:
            pos_embed = get_2d_sincos_pos_embed(
                self.pos_embed.shape[-1], int(self.x_embedder.num_patches**0.5)
            )
            self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

    def unpatchify(self, x):
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(shape=(x.shape[0], c, h * p, h * p))

    def _get_condition(self, hidden_states, t, y):
        t = (t * 1000.0).to(hidden_states)
        timestep_condition = self.t_embedder(t)
        raw_text = y
        if self.has_text:
            y = self.y_embedder(raw_text)
            c = timestep_condition + y.mean(dim=1)
        elif self.num_classes > 0:
            c = timestep_condition + self.y_embedder(y, self.training)
        else:
            c = timestep_condition
        return c, y, timestep_condition, raw_text

    def _apply_decoder_stage(
        self,
        resolution,
        decoder_map,
        skip_map,
        c,
        decoder_text,
        stage_router_weight=None,
    ):
        disable_stage = resolution in self.disabled_stage_resolutions
        force_stage_gate_value = self.force_stage_gate_values.get(resolution)
        stage = self.decoder_stages[self.decoder_stage_resolutions.index(resolution)]
        return stage(
            decoder_map,
            skip_map,
            c,
            text=decoder_text,
            disable_stage=disable_stage,
            force_stage_gate_value=force_stage_gate_value,
            gate_floor=self.gate_floor,
            stage_router_weight=stage_router_weight,
        )

    def _select_dynamic_bottleneck_resolutions(
        self,
        stage_router_weights,
        batch_size,
        device,
    ):
        selected_masks = {}
        for resolution in self.dynamic_bottleneck_candidates_ascending:
            weights = stage_router_weights.get(resolution)
            if weights is None:
                selected = torch.zeros(batch_size, dtype=torch.bool, device=device)
            else:
                selected = weights.detach().reshape(batch_size, -1).amax(dim=1) > 0
            selected_masks[resolution] = selected

        selected_stack = torch.stack(
            [
                selected_masks[resolution]
                for resolution in self.dynamic_bottleneck_candidates_ascending
            ],
            dim=1,
        )
        selected_counts = selected_stack.sum(dim=1)
        candidate_tensor = torch.tensor(
            self.dynamic_bottleneck_candidates_ascending,
            dtype=torch.long,
            device=device,
        )
        first_selected = selected_stack.to(torch.int64).argmax(dim=1)
        bottleneck_resolutions = candidate_tensor[first_selected]
        fallback_mask = selected_counts == 0
        if bool(fallback_mask.any().item()):
            bottleneck_resolutions = torch.where(
                fallback_mask,
                candidate_tensor[0],
                bottleneck_resolutions,
            )
        return bottleneck_resolutions, selected_masks, selected_counts

    def _apply_decoder_anchor_processor_for_dynamic(
        self,
        decoder_map,
        c,
        decoder_text,
        decoder_stage_stats,
    ):
        if self.decoder_anchor_processor is None:
            return decoder_map
        anchor_stats = {
            "resolution": int(self.decoder_anchor_resolution),
            "input_dim": int(self.decoder_stage_dims[self.decoder_anchor_resolution]),
            "output_dim": int(self.decoder_stage_dims[self.decoder_anchor_resolution]),
            "skip_used": 0.0,
            "is_anchor_stage": 1.0,
            "uses_decoder_anchor_processor": 1.0,
            "dynamic_bottleneck_anchor_processor": 1.0,
        }
        if decoder_text is not None:
            anchor_stats["decoder_text_input_dim"] = int(decoder_text.shape[-1])
        if self.decoder_anchor_resolution in self.disabled_stage_resolutions:
            anchor_stats["disabled"] = 1.0
        else:
            anchor_condition = self.decoder_anchor_condition_proj(c)
            anchor_text = (
                self.decoder_anchor_text_proj(decoder_text)
                if decoder_text is not None
                else None
            )
            if anchor_text is not None:
                anchor_stats["decoder_text_dim"] = int(anchor_text.shape[-1])
            decoder_map = self.decoder_anchor_pre_mamba_blocks(decoder_map)
            decoder_map, block_stats = self.decoder_anchor_processor(
                decoder_map, anchor_condition, text=anchor_text
            )
            decoder_map = self.decoder_anchor_post_mamba_blocks(decoder_map)
            anchor_stats.update(block_stats)
        decoder_stage_stats.append(anchor_stats)
        return decoder_map

    def _start_decoder_from_dynamic_bottleneck(
        self,
        bottleneck_resolution,
        skip_maps,
        stage_router_weights,
        c,
        decoder_text,
        decoder_stage_stats,
    ):
        router_weight = stage_router_weights.get(bottleneck_resolution)
        if bottleneck_resolution == self.fusion_anchor_resolution:
            decoder_map = self.bottleneck_proj(skip_maps[bottleneck_resolution])
            start_stats = {
                "resolution": int(bottleneck_resolution),
                "dynamic_bottleneck_start": 1.0,
                "started_from_static_bottleneck": 1.0,
            }
            if router_weight is not None:
                decoder_map = decoder_map * router_weight
                start_stats["stage_router_weight"] = router_weight.mean().detach()
            decoder_stage_stats.append(start_stats)
            if bottleneck_resolution == self.decoder_anchor_resolution:
                decoder_map = self._apply_decoder_anchor_processor_for_dynamic(
                    decoder_map,
                    c,
                    decoder_text,
                    decoder_stage_stats,
                )
            return decoder_map, bottleneck_resolution

        if bottleneck_resolution == self.decoder_anchor_resolution and self.anchor_builder is not None:
            stage = self.anchor_builder
        else:
            if bottleneck_resolution not in self.decoder_stage_resolutions:
                raise RuntimeError(
                    "dynamic bottleneck resolution is not reachable by decoder "
                    f"stages: {bottleneck_resolution}; "
                    f"decoder_stage_resolutions={self.decoder_stage_resolutions}"
                )
            stage = self.decoder_stages[
                self.decoder_stage_resolutions.index(bottleneck_resolution)
            ]
        decoder_map, stage_stats = stage.forward_from_skip(
            skip_maps[bottleneck_resolution],
            c,
            text=decoder_text,
            disable_stage=bottleneck_resolution in self.disabled_stage_resolutions,
            force_stage_gate_value=self.force_stage_gate_values.get(
                bottleneck_resolution
            ),
            gate_floor=self.gate_floor,
            stage_router_weight=router_weight,
        )
        stage_stats["dynamic_bottleneck_start"] = 1.0
        stage_stats["dynamic_bottleneck_resolution"] = int(bottleneck_resolution)
        decoder_stage_stats.append(stage_stats)
        return decoder_map, bottleneck_resolution

    def _select_dynamic_bottleneck_resolution_batch1(
        self,
        stage_router_weights,
        device,
    ):
        selected_masks = {}
        for resolution in self.dynamic_bottleneck_candidates_ascending:
            weights = stage_router_weights.get(resolution)
            if weights is None:
                selected = torch.zeros(1, dtype=torch.bool, device=device)
            else:
                selected = weights.detach().reshape(1, -1).amax(dim=1) > 0
            selected_masks[resolution] = selected

        selected_stack = torch.stack(
            [
                selected_masks[resolution]
                for resolution in self.dynamic_bottleneck_candidates_ascending
            ],
            dim=1,
        )
        selected_counts = selected_stack.sum(dim=1)
        candidate_tensor = torch.tensor(
            self.dynamic_bottleneck_candidates_ascending,
            dtype=torch.long,
            device=device,
        )
        first_selected = selected_stack.to(torch.int64).argmax(dim=1)
        fallback_index = torch.zeros_like(first_selected)
        selected_index = torch.where(selected_counts == 0, fallback_index, first_selected)
        bottleneck_resolution = int(candidate_tensor[selected_index[0]].item())
        return bottleneck_resolution, selected_masks, selected_counts[0]

    def _run_dynamic_bottleneck_decoder_batch1_fast_path(
        self,
        bottleneck_map,
        skip_maps,
        c,
        decoder_text,
        stage_router_weights,
    ):
        bottleneck_resolution, selected_masks, selected_count = (
            self._select_dynamic_bottleneck_resolution_batch1(
                stage_router_weights,
                device=bottleneck_map.device,
            )
        )
        decoder_stage_stats = []
        collect_runtime_stats = bool(getattr(self, "collect_runtime_stats", True))

        decoder_map, decoder_start_resolution = (
            self._start_decoder_from_dynamic_bottleneck(
                bottleneck_resolution,
                skip_maps,
                stage_router_weights,
                c,
                decoder_text,
                decoder_stage_stats,
            )
        )
        for resolution in self.decoder_stage_resolutions:
            if resolution <= decoder_start_resolution:
                continue
            decoder_map, stage_stats = self._apply_decoder_stage(
                resolution,
                decoder_map,
                skip_maps.get(resolution),
                c,
                decoder_text,
                stage_router_weight=stage_router_weights.get(resolution),
            )
            stage_stats["dynamic_bottleneck_resolution"] = int(bottleneck_resolution)
            if collect_runtime_stats:
                decoder_stage_stats.append(stage_stats)

        if not collect_runtime_stats:
            return decoder_map, decoder_stage_stats, {
                "dynamic_bottleneck_enabled": True,
                "dynamic_bottleneck_batch1_fast_path": True,
            }

        selected_fractions = {
            resolution: selected_masks[resolution].float().mean().detach()
            for resolution in self.dynamic_bottleneck_candidates_ascending
        }
        bottleneck_fractions = {
            resolution: bottleneck_map.new_tensor(
                1.0 if int(resolution) == int(bottleneck_resolution) else 0.0
            ).detach()
            for resolution in self.dynamic_bottleneck_candidates_ascending
        }
        start_weight = stage_router_weights.get(bottleneck_resolution)
        dynamic_stats = {
            "dynamic_bottleneck_enabled": True,
            "dynamic_bottleneck_batch1_fast_path": True,
            "dynamic_bottleneck_candidates": list(self.dynamic_bottleneck_candidates),
            "dynamic_selected_fractions": selected_fractions,
            "dynamic_bottleneck_fractions": bottleneck_fractions,
            "dynamic_selected_count_mean": selected_count.float().detach(),
            "dynamic_selected_count_min": selected_count.float().detach(),
            "dynamic_selected_count_max": selected_count.float().detach(),
            "dynamic_bottleneck_metrics": [
                {
                    "resolution": int(bottleneck_resolution),
                    "sample_fraction": bottleneck_map.new_tensor(1.0).detach(),
                    "start_weight": (
                        start_weight.mean().detach()
                        if start_weight is not None
                        else bottleneck_map.new_tensor(0.0).detach()
                    ),
                    "output_norm": decoder_map.norm(dim=-1).mean().detach(),
                }
            ],
        }
        return decoder_map, decoder_stage_stats, dynamic_stats

    def _run_dynamic_bottleneck_decoder(
        self,
        bottleneck_map,
        skip_maps,
        c,
        decoder_text,
        stage_router_weights,
    ):
        batch_size = bottleneck_map.shape[0]
        if (
            self.use_dynamic_bottleneck_batch1_fast_path
            and int(batch_size) == 1
        ):
            return self._run_dynamic_bottleneck_decoder_batch1_fast_path(
                bottleneck_map,
                skip_maps,
                c,
                decoder_text,
                stage_router_weights,
            )
        bottleneck_resolutions, selected_masks, selected_counts = (
            self._select_dynamic_bottleneck_resolutions(
                stage_router_weights,
                batch_size=batch_size,
                device=bottleneck_map.device,
            )
        )
        final_maps = None
        decoder_stage_stats = []
        dynamic_bottleneck_metrics = []
        collect_runtime_stats = bool(getattr(self, "collect_runtime_stats", True))

        for bottleneck_resolution in self.dynamic_bottleneck_candidates_ascending:
            group_mask = bottleneck_resolutions == bottleneck_resolution
            group_count = int(group_mask.sum().item())
            if group_count == 0:
                continue
            group_indices = group_mask.nonzero(as_tuple=False).flatten()
            group_c = c.index_select(0, group_indices)
            group_decoder_text = (
                decoder_text.index_select(0, group_indices)
                if decoder_text is not None
                else None
            )
            group_skip_maps = {
                resolution: stage_map.index_select(0, group_indices)
                for resolution, stage_map in skip_maps.items()
            }
            group_router_weights = {
                resolution: weights.index_select(0, group_indices)
                for resolution, weights in stage_router_weights.items()
            }

            decoder_map, decoder_start_resolution = (
                self._start_decoder_from_dynamic_bottleneck(
                    bottleneck_resolution,
                    group_skip_maps,
                    group_router_weights,
                    group_c,
                    group_decoder_text,
                    decoder_stage_stats,
                )
            )
            for resolution in self.decoder_stage_resolutions:
                if resolution <= decoder_start_resolution:
                    continue
                decoder_map, stage_stats = self._apply_decoder_stage(
                    resolution,
                    decoder_map,
                    group_skip_maps.get(resolution),
                    group_c,
                    group_decoder_text,
                    stage_router_weight=group_router_weights.get(resolution),
                )
                stage_stats["dynamic_bottleneck_resolution"] = int(
                    bottleneck_resolution
                )
                if collect_runtime_stats:
                    decoder_stage_stats.append(stage_stats)

            if final_maps is None:
                final_maps = torch.zeros(
                    batch_size,
                    decoder_map.shape[1],
                    decoder_map.shape[2],
                    decoder_map.shape[3],
                    device=decoder_map.device,
                    dtype=decoder_map.dtype,
                )
            final_maps.index_copy_(0, group_indices, decoder_map)
            if collect_runtime_stats:
                start_weight = group_router_weights.get(bottleneck_resolution)
                dynamic_bottleneck_metrics.append(
                    {
                        "resolution": int(bottleneck_resolution),
                        "sample_fraction": group_mask.float().mean().detach(),
                        "start_weight": (
                            start_weight.mean().detach()
                            if start_weight is not None
                            else bottleneck_map.new_tensor(0.0).detach()
                        ),
                        "output_norm": decoder_map.norm(dim=-1).mean().detach(),
                    }
                )

        if final_maps is None:
            raise RuntimeError("dynamic bottleneck decoder produced no decoder groups")

        if not collect_runtime_stats:
            return final_maps, decoder_stage_stats, {"dynamic_bottleneck_enabled": True}

        selected_fractions = {
            resolution: selected_masks[resolution].float().mean().detach()
            for resolution in self.dynamic_bottleneck_candidates_ascending
        }
        bottleneck_fractions = {
            resolution: (bottleneck_resolutions == resolution).float().mean().detach()
            for resolution in self.dynamic_bottleneck_candidates_ascending
        }
        dynamic_stats = {
            "dynamic_bottleneck_enabled": True,
            "dynamic_bottleneck_candidates": list(self.dynamic_bottleneck_candidates),
            "dynamic_selected_fractions": selected_fractions,
            "dynamic_bottleneck_fractions": bottleneck_fractions,
            "dynamic_selected_count_mean": selected_counts.float().mean().detach(),
            "dynamic_selected_count_min": selected_counts.float().amin().detach(),
            "dynamic_selected_count_max": selected_counts.float().amax().detach(),
            "dynamic_bottleneck_metrics": dynamic_bottleneck_metrics,
        }
        return final_maps, decoder_stage_stats, dynamic_stats

    def _apply_encoder_processor(
        self,
        processor,
        context_map,
        c,
        text,
        resolution,
        base_depth,
        controller_scale_prior,
        t=None,
        upfront_encoder_depth=None,
    ):
        if isinstance(processor, SparseScanTypeRoutedMambaProcessor):
            del base_depth, controller_scale_prior, t
            if self.scan_type_router is None:
                raise RuntimeError(
                    "SparseScanTypeRoutedMambaProcessor requires scan_type_router"
                )
            (
                router_weights,
                probabilities,
                selected_indices,
                selected_mask,
                router_stats,
            ) = (
                self.scan_type_router(c, resolution)
            )
            aux_loss = router_stats.get("_scan_router_aux_loss_tensor")
            if aux_loss is not None:
                if self.latest_scan_router_aux_loss is None:
                    self.latest_scan_router_aux_loss = aux_loss
                else:
                    self.latest_scan_router_aux_loss = (
                        self.latest_scan_router_aux_loss + aux_loss
                    )
            return processor(
                context_map,
                c,
                text=text,
                router_weights=router_weights,
                probabilities=probabilities,
                selected_indices=selected_indices,
                selected_mask=selected_mask,
                router_stats=router_stats,
            )
        if isinstance(processor, OrdinalRoutedEncoderMambaDepthProcessor):
            output, stats = processor(context_map, c, text=text, t=t)
            aux_loss = stats.get("_router_aux_loss_tensor")
            if aux_loss is not None:
                if self.latest_router_aux_loss is None:
                    self.latest_router_aux_loss = aux_loss
                else:
                    self.latest_router_aux_loss = self.latest_router_aux_loss + aux_loss
            return output, stats
        if isinstance(processor, RoutedEncoderMambaDepthProcessor):
            controller_depth = upfront_encoder_depth
            if controller_depth is None and self.integrated_router_controller is not None:
                controller_depth = self.integrated_router_controller.compute_encoder_depth(
                    c,
                    context_map,
                    resolution,
                    base_depth,
                    controller_scale_prior,
                )
            return processor(
                context_map,
                c,
                text=text,
                router_logits=(
                    None if controller_depth is None else controller_depth["logits"]
                ),
                controller_stats=(
                    None if controller_depth is None else controller_depth["stats"]
                ),
            )
        dsde_v3_external = None
        if (
            self.integrated_scan_context_router_v1 is not None
            and int(resolution) in self.integrated_scan_context_stages
        ):
            dsde_v3_external = (
                self.integrated_scan_context_router_v1.compute_scan_logits(
                    c,
                    resolution,
                )
            )
        output, stats = processor(
            context_map,
            c=c,
            text=text,
            t=t,
            dsde_v3_external_logits=(
                None if dsde_v3_external is None else dsde_v3_external["logits"]
            ),
            dsde_v3_external_stats=(
                None if dsde_v3_external is None else dsde_v3_external["stats"]
            ),
        )
        aux_loss = stats.get("_dsde_aux_loss_tensor")
        if aux_loss is not None:
            if self.latest_dsde_aux_loss is None:
                self.latest_dsde_aux_loss = aux_loss
            else:
                self.latest_dsde_aux_loss = self.latest_dsde_aux_loss + aux_loss
        aux_loss = stats.get("_dsde_v3_aux_loss_tensor")
        if aux_loss is not None:
            if self.latest_dsde_v3_aux_loss is None:
                self.latest_dsde_v3_aux_loss = aux_loss
            else:
                self.latest_dsde_v3_aux_loss = (
                    self.latest_dsde_v3_aux_loss + aux_loss
                )
        aux_loss = stats.get("_dsde_v4_aux_loss_tensor")
        if aux_loss is not None:
            if self.latest_dsde_v4_aux_loss is None:
                self.latest_dsde_v4_aux_loss = aux_loss
            else:
                self.latest_dsde_v4_aux_loss = (
                    self.latest_dsde_v4_aux_loss + aux_loss
                )
        aux_loss = stats.get("_dsde_v5_aux_loss_tensor")
        if aux_loss is not None:
            if self.latest_dsde_v5_aux_loss is None:
                self.latest_dsde_v5_aux_loss = aux_loss
            else:
                self.latest_dsde_v5_aux_loss = (
                    self.latest_dsde_v5_aux_loss + aux_loss
                )
        return output, stats

    def _apply_hierarchy_downsampler(
        self,
        downsampler,
        current_map,
        c,
        out_resolution,
        controller_scale_prior,
        upfront_compression=None,
    ):
        if isinstance(downsampler, PhaseFoldCMRDownsample2d):
            controller_compression = upfront_compression
            if (
                controller_compression is None
                and
                self.integrated_router_controller is not None
                and controller_scale_prior is not None
            ):
                controller_compression = (
                    self.integrated_router_controller.compute_compression(
                        c,
                        current_map,
                        out_resolution,
                        self.hierarchy_stage_depth,
                        controller_scale_prior,
                    )
                )
            current_map, compression_stats = downsampler(
                current_map,
                c,
                external_logits=(
                    None
                    if controller_compression is None
                    else controller_compression["logits"]
                ),
                channel_gate=(
                    None
                    if controller_compression is None
                    else controller_compression["channel_gate"]
                ),
            )
            if controller_compression is not None:
                compression_stats.update(controller_compression["stats"])
            aux_loss = compression_stats.get("_cmr_aux_loss_tensor")
            if aux_loss is not None:
                if self.latest_router_aux_loss is None:
                    self.latest_router_aux_loss = aux_loss
                else:
                    self.latest_router_aux_loss = self.latest_router_aux_loss + aux_loss
            compression_stats["output_resolution"] = int(out_resolution)
            return current_map, compression_stats

        if isinstance(downsampler, RoutedCompressionDownsample2d):
            controller_compression = upfront_compression
            if (
                controller_compression is None
                and
                self.integrated_router_controller is not None
                and controller_scale_prior is not None
            ):
                controller_compression = (
                    self.integrated_router_controller.compute_compression(
                        c,
                        current_map,
                        out_resolution,
                        self.hierarchy_stage_depth,
                        controller_scale_prior,
                    )
                )
            current_map, compression_stats = downsampler(
                current_map,
                c,
                external_logits=(
                    None
                    if controller_compression is None
                    else controller_compression["logits"]
                ),
                channel_gate=(
                    None
                    if controller_compression is None
                    else controller_compression["channel_gate"]
                ),
            )
            if controller_compression is not None:
                compression_stats.update(controller_compression["stats"])
            compression_stats["output_resolution"] = int(out_resolution)
            return current_map, compression_stats

        return downsampler(current_map), None

    def forward_backbone(self, hidden_states, t, y=None):
        hidden_states = self.x_embedder(hidden_states)
        c, y, timestep_condition, raw_text = self._get_condition(hidden_states, t, y)
        decoder_text = raw_text if self.has_text else y
        controller_scale_prior = None
        if self.integrated_router_controller is not None:
            controller_scale_prior = self.integrated_router_controller.compute_scale_prior(c)

        if self.pos_embed is not None:
            hidden_states = hidden_states + self.pos_embed

        routing_context_map = tokens_to_map(hidden_states, self.hierarchy_input_size)
        initial_map = self.highres_local_stem(routing_context_map)

        upfront_encoder_plan = None
        if (
            self.use_upfront_encoder_routing_plan
            and self.integrated_router_controller is not None
            and controller_scale_prior is not None
        ):
            compression_specs = [
                (layout["output_resolution"][0], self.hierarchy_stage_depth)
                for layout in self.hierarchy_stage_layout
            ]
            encoder_depth_specs = [
                (self.patch_side_len, self.highres_stage_depth),
                *[
                    (layout["output_resolution"][0], self.hierarchy_stage_depth)
                    for layout in self.hierarchy_stage_layout
                    if layout["output_resolution"][0] > self.fusion_anchor_resolution
                ],
                (self.fusion_anchor_resolution, self.bottleneck_stage_depth),
            ]
            upfront_encoder_plan = (
                self.integrated_router_controller.compute_upfront_encoder_routing_plan(
                    c,
                    controller_scale_prior,
                    compression_specs,
                    encoder_depth_specs,
                    cmr_to_edr_scale=self.upfront_encoder_routing_cmr_to_edr_scale,
                    context_map=routing_context_map,
                )
            )
        highres_map, highres_stats = self._apply_encoder_processor(
            self.highres_processor,
            initial_map,
            c,
            y,
            self.patch_side_len,
            self.highres_stage_depth,
            controller_scale_prior,

            t=t,
            upfront_encoder_depth=(
                None
                if upfront_encoder_plan is None
                else upfront_encoder_plan["encoder_depth"].get(self.patch_side_len)
            ),
        )
        encoder_stage_stats = [dict(stage_idx=0, **highres_stats)]
        skip_maps = {self.patch_side_len: highres_map}
        compression_stage_stats = []

        current_map = highres_map
        for stage_idx, (layout, downsampler) in enumerate(
            zip(self.hierarchy_stage_layout, self.downsamplers), start=1
        ):
            out_resolution = layout["output_resolution"][0]
            current_map, compression_stats = self._apply_hierarchy_downsampler(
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
            if compression_stats is not None:
                compression_stage_stats.append(compression_stats)
            if out_resolution > self.fusion_anchor_resolution:
                current_map, processor_stats = self._apply_encoder_processor(
                    self.encoder_processors[str(out_resolution)],
                    current_map,
                    c,
                    y,
                    out_resolution,
                    self.hierarchy_stage_depth,
                    controller_scale_prior,

                    t=t,
                    upfront_encoder_depth=(
                        None
                        if upfront_encoder_plan is None
                        else upfront_encoder_plan["encoder_depth"].get(out_resolution)
                    ),
                )
                if out_resolution in self.required_skip_resolutions:
                    skip_maps[out_resolution] = current_map
            else:
                current_map, processor_stats = self._apply_encoder_processor(
                    self.bottleneck_processor,
                    current_map,
                    c,
                    y,
                    out_resolution,
                    self.bottleneck_stage_depth,
                    controller_scale_prior,

                    t=t,
                    upfront_encoder_depth=(
                        None
                        if upfront_encoder_plan is None
                        else upfront_encoder_plan["encoder_depth"].get(out_resolution)
                    ),
                )
            encoder_stage_stats.append(
                {
                    "stage_idx": stage_idx,
                    "input_resolution": layout["input_resolution"],
                    "output_resolution": layout["output_resolution"],
                    "stride": layout["stride"],
                    **processor_stats,
                }
            )

        bottleneck_map = current_map
        skip_maps[self.fusion_anchor_resolution] = bottleneck_map
        stage_router_weights = {}
        stage_router_stats = {}
        if self.integrated_router_controller is not None:
            stage_router_weights, stage_router_stats = (
                self.integrated_router_controller.compute_stage_weights(
                    c,
                    skip_maps,
                    controller_scale_prior,
                )
            )
        elif self.stage_contribution_router is not None:
            stage_router_weights, stage_router_stats = self.stage_contribution_router(
                c,
                skip_maps,
            )
        aux_4x4_stats = None
        if self.use_dynamic_bottleneck:
            decoder_map, decoder_stage_stats, dynamic_bottleneck_stats = (
                self._run_dynamic_bottleneck_decoder(
                    bottleneck_map,
                    skip_maps,
                    c,
                    decoder_text,
                    stage_router_weights,
                )
            )
            stage_router_stats.update(dynamic_bottleneck_stats)
        else:
            decoder_map = self.bottleneck_proj(bottleneck_map)
            if not isinstance(decoder_map, torch.Tensor):
                decoder_map = bottleneck_map
            anchor_router_weight = stage_router_weights.get(self.fusion_anchor_resolution)
            if anchor_router_weight is not None:
                decoder_map = decoder_map * anchor_router_weight
            decoder_stage_stats = []
            if self.anchor_builder is not None:
                anchor_skip_map = skip_maps.get(self.decoder_anchor_resolution)
                decoder_map, anchor_stats = self.anchor_builder(
                    decoder_map,
                    anchor_skip_map,
                    c,
                    text=decoder_text,
                    disable_stage=self.decoder_anchor_resolution in self.disabled_stage_resolutions,
                    force_stage_gate_value=self.force_stage_gate_values.get(
                        self.decoder_anchor_resolution
                    ),
                    gate_floor=self.gate_floor,
                    stage_router_weight=stage_router_weights.get(
                        self.decoder_anchor_resolution
                    ),
                )
                anchor_stats["is_anchor_stage"] = 1.0
                decoder_stage_stats.append(anchor_stats)
            if self.decoder_anchor_processor is not None:
                anchor_stats = {
                    "resolution": int(self.decoder_anchor_resolution),
                    "input_dim": int(
                        self.decoder_stage_dims[self.decoder_anchor_resolution]
                    ),
                    "output_dim": int(
                        self.decoder_stage_dims[self.decoder_anchor_resolution]
                    ),
                    "skip_used": 0.0,
                    "is_anchor_stage": 1.0,
                    "uses_decoder_anchor_processor": 1.0,
                    "uses_decoder_text_proj": 1.0,
                }
                if decoder_text is not None:
                    anchor_stats["decoder_text_input_dim"] = int(decoder_text.shape[-1])
                if self.decoder_anchor_resolution in self.disabled_stage_resolutions:
                    anchor_stats["disabled"] = 1.0
                else:
                    anchor_condition = self.decoder_anchor_condition_proj(c)
                    anchor_text = (
                        self.decoder_anchor_text_proj(decoder_text)
                        if decoder_text is not None
                        else None
                    )
                    if anchor_text is not None:
                        anchor_stats["decoder_text_dim"] = int(anchor_text.shape[-1])
                    decoder_map = self.decoder_anchor_pre_mamba_blocks(decoder_map)
                    decoder_map, block_stats = self.decoder_anchor_processor(
                        decoder_map, anchor_condition, text=anchor_text
                    )
                    decoder_map = self.decoder_anchor_post_mamba_blocks(decoder_map)
                    anchor_stats.update(block_stats)
                decoder_stage_stats.append(anchor_stats)
            if (
                self.aux_4x4_context_adapter is not None
                and self.aux_4x4_inject_target == "decoder_anchor"
            ):
                decoder_map, aux_4x4_stats = self.aux_4x4_context_adapter(
                    bottleneck_map,
                    decoder_map,
                    c,
                )
            for resolution in self.decoder_stage_resolutions:
                skip_map = skip_maps.get(resolution)
                decoder_map, stage_stats = self._apply_decoder_stage(
                    resolution,
                    decoder_map,
                    skip_map,
                    c,
                    decoder_text,
                    stage_router_weight=stage_router_weights.get(resolution),
            )
                decoder_stage_stats.append(stage_stats)

        collect_runtime_stats = bool(getattr(self, "collect_runtime_stats", True))
        final_map_pre_norm = (
            decoder_map.norm(dim=-1).mean().detach()
            if collect_runtime_stats
            else None
        )
        final_tokens = map_to_tokens(decoder_map)
        if not self.fused_add_norm:
            final_tokens = self.norm_f(final_tokens.to(dtype=self.norm_f.weight.dtype))
        else:
            fused_add_norm_fn = (
                rms_norm_fn if isinstance(self.norm_f, RMSNorm) else layer_norm_fn
            )
            final_tokens = fused_add_norm_fn(
                final_tokens,
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,
                residual=None,
                prenorm=False,
                residual_in_fp32=False,
            )
        final_map = tokens_to_map(final_tokens, decoder_map.shape[1:3])

        if not collect_runtime_stats:
            self.latest_hierarchy_stats = {}
            self.latest_factorized_router_stats = {}
            self.latest_fusion_stats = {}
            self.latest_backbone_stats = {}
            return {
                "final_map": final_map,
                "bottleneck_map": bottleneck_map,
                "skip_maps": skip_maps,
                "condition": c,
                "timestep_condition": timestep_condition,
                "stage_router_weights": stage_router_weights,
            }

        self.latest_hierarchy_stats = {
            "enabled": True,
            "num_stages": len(encoder_stage_stats),
            "final_h": int(self.fusion_anchor_resolution),
            "final_w": int(self.fusion_anchor_resolution),
            "reached_global_context": float(self.hierarchy_reaches_global_context),
            "stage_metrics": encoder_stage_stats,
            "compression_metrics": compression_stage_stats,
        }
        self.latest_factorized_router_stats = {
            "enabled": float(
                self.stage_contribution_router is not None
                or self.integrated_router_controller is not None
            ),
            "use_integrated_router_controller": float(
                self.integrated_router_controller is not None
            ),
            "use_encoder_mamba_depth_router": float(
                self.use_encoder_mamba_depth_router
            ),
            "use_encoder_mamba_depth_router_v2": float(
                self.use_encoder_mamba_depth_router_v2
            ),
            "encoder_mamba_depth_router_stages": sorted(
                self.encoder_mamba_depth_router_stages
            ),
            "use_mamba_size_router": float(self.use_mamba_size_router),
            "use_compression_router": float(self.use_compression_router),
            "use_dynamic_bottleneck": float(self.use_dynamic_bottleneck),
            "routed_stage_resolutions": list(self.routed_stage_resolutions),
            "routed_stage_count": int(self.routed_stage_count),
            "include_anchor_in_stage_router": float(
                self.include_anchor_in_stage_router
            ),
            "stage_router": stage_router_stats,
            "compression_metrics": compression_stage_stats,
        }
        self.latest_fusion_stats = {
            "enabled": True,
            "selected_stage_resolutions": list(self.fusion_selected_stages),
            "anchor_resolution": int(self.decoder_anchor_resolution),
            "bottleneck_resolution": int(self.fusion_anchor_resolution),
            "dynamic_bottleneck_enabled": float(self.use_dynamic_bottleneck),
            "dynamic_bottleneck_candidates": list(self.dynamic_bottleneck_candidates),
            "stage_dim": int(self.fusion_stage_dim),
            "stage_dims": {
                resolution: int(dim)
                for resolution, dim in sorted(self.decoder_stage_dims.items())
            },
            "fusion_mode": self.fusion_mode,
            "gate_type": self.fusion_gate_type,
            "pos_embed_type": self.fusion_pos_embed_type,
            "block_depth": int(self.fusion_block_depth),
            "fusion_conv_depth": int(self.fusion_conv_depth),
            "fusion_pre_mamba_conv_depth": int(self.fusion_pre_mamba_conv_depth),
            "fusion_post_mamba_conv_depth": int(self.fusion_post_mamba_conv_depth),
            "anchor_builder_depth": int(self.anchor_builder_depth),
            "anchor_builder_stage_depth": int(self.anchor_builder_stage_depth),
            "channel_gate_stages": sorted(self.fusion_channel_gate_stages),
            "local_mamba_stage_resolutions": sorted(self.local_mamba_stage_resolutions),
            "spatial_gate_enabled": float(self.fusion_use_spatial_gate),
            "final_skip_refiner_enabled": float(self.final_skip_refiner is not None),
            "final_skip_refiner_depth": int(self.final_skip_refiner_depth),
            "final_skip_refiner_conv_type": self.final_skip_refiner_conv_type,
            "final_skip_refiner_use_channel_gate": float(
                self.final_skip_refiner_use_channel_gate
            ),
            "final_skip_refiner_use_spatial_gate": float(
                self.final_skip_refiner_use_spatial_gate
            ),
            "aux_4x4_context_enabled": float(self.aux_4x4_context_adapter is not None),
            "aux_4x4_inject_target": self.aux_4x4_inject_target,
            "aux_4x4_context_resolution": int(self.aux_4x4_context_resolution),
            "aux_4x4_target_resolution": int(self.aux_4x4_target_resolution),
            "aux_4x4_prepool_depth": int(self.aux_4x4_prepool_depth),
            "aux_4x4_context_depth": int(self.aux_4x4_context_depth),
            "aux_4x4_fusion_depth": int(self.aux_4x4_fusion_depth),
            "aux_4x4_use_timestep_gate": float(self.aux_4x4_use_timestep_gate),
            "aux_4x4_residual_scale_multiplier": float(
                self.aux_4x4_residual_scale_multiplier
            ),
            "stage_depths": {
                resolution: int(depth)
                for resolution, depth in sorted(self.decoder_stage_depths.items())
            },
            "prediction_head_type": self.fusion_prediction_head_type,
            "decoder_stage_metrics": decoder_stage_stats,
            "runtime_overrides": self.get_fusion_runtime_overrides(),
            "factorized_router": self.latest_factorized_router_stats,
        }
        if aux_4x4_stats is not None:
            self.latest_fusion_stats["aux_4x4_context_metrics"] = aux_4x4_stats
        for stage_stats in decoder_stage_stats:
            resolution = stage_stats["resolution"]
            if "gate_mean" in stage_stats:
                self.latest_fusion_stats.setdefault("stage_gate_means", {})[resolution] = stage_stats[
                    "gate_mean"
                ]
                self.latest_fusion_stats.setdefault("stage_gate_stds", {})[resolution] = stage_stats[
                    "gate_std"
                ]
                self.latest_fusion_stats.setdefault("stage_raw_gate_means", {})[resolution] = stage_stats[
                    "raw_gate_mean"
                ]
                self.latest_fusion_stats.setdefault("stage_raw_gate_stds", {})[resolution] = stage_stats[
                    "raw_gate_std"
                ]
                self.latest_fusion_stats.setdefault("stage_feature_norms", {})[resolution] = stage_stats[
                    "output_norm"
                ]

        self.latest_backbone_stats = {
            "final_map_pre_norm": final_map_pre_norm,
            "final_map_post_norm": final_map.norm(dim=-1).mean().detach(),
            "timestep_condition_norm": timestep_condition.norm(dim=-1).mean().detach(),
            "highres_processor_norm": highres_stats["output_norm"],
            "downsample_premix_depth": float(self.downsample_premix_depth),
            "downsample_uses_separable_conv": float(
                self.downsample_conv_type == "separable"
            ),
            "highres_local_uses_separable_conv": float(
                self.highres_local_conv_type == "separable"
            ),
        }
        return {
            "final_map": final_map,
            "bottleneck_map": bottleneck_map,
            "skip_maps": skip_maps,
            "condition": c,
            "timestep_condition": timestep_condition,
            "stage_router_weights": stage_router_weights,
        }

    def forward_prediction_head(self, backbone_output):
        final_skip_refiner_stats = None
        aux_4x4_stats = None
        if isinstance(backbone_output, dict):
            final_map = backbone_output["final_map"]
            if self.final_skip_refiner is not None:
                skip_map = backbone_output["skip_maps"].get(self.patch_side_len)
                condition = backbone_output["condition"]
                final_map, final_skip_refiner_stats = self.final_skip_refiner(
                    final_map,
                    skip_map,
                    condition,
                    disable_skip=self.patch_side_len in self.disabled_stage_resolutions,
                    force_skip_gate_value=self.force_stage_gate_values.get(self.patch_side_len),
                    gate_floor=self.gate_floor,
                    stage_router_weight=backbone_output.get(
                        "stage_router_weights", {}
                    ).get(self.patch_side_len),
                )
            if (
                self.aux_4x4_context_adapter is not None
                and self.aux_4x4_inject_target == "final_map"
            ):
                final_map, aux_4x4_stats = self.aux_4x4_context_adapter(
                    backbone_output["bottleneck_map"],
                    final_map,
                    backbone_output["condition"],
                )
        else:
            final_map = backbone_output
        if final_skip_refiner_stats is not None:
            self.latest_backbone_stats["final_skip_refined_norm"] = (
                final_map.norm(dim=-1).mean().detach()
            )
            self.latest_fusion_stats["final_skip_refiner_metrics"] = final_skip_refiner_stats
        if aux_4x4_stats is not None:
            self.latest_backbone_stats["final_map_aux_refined_norm"] = (
                final_map.norm(dim=-1).mean().detach()
            )
            self.latest_fusion_stats["aux_4x4_context_metrics"] = aux_4x4_stats
        predicted_tokens = self.prediction_head(final_map)
        return self.unpatchify(predicted_tokens)

    def forward_transport(self, hidden_states, t, y=None):
        self.latest_router_aux_loss = None
        self.latest_scan_router_aux_loss = None
        self.latest_dsde_aux_loss = None
        self.latest_dsde_v3_aux_loss = None
        self.latest_dsde_v4_aux_loss = None
        self.latest_dsde_v5_aux_loss = None
        self.latest_integrated_scan_context_aux_loss = None
        backbone_output = self.forward_backbone(hidden_states, t, y=y)
        return self.forward_prediction_head(backbone_output)

    def forward(self, hidden_states, t, y=None):
        self.latest_router_aux_loss = None
        self.latest_scan_router_aux_loss = None
        self.latest_dsde_aux_loss = None
        self.latest_dsde_v3_aux_loss = None
        self.latest_dsde_v4_aux_loss = None
        self.latest_dsde_v5_aux_loss = None
        self.latest_integrated_scan_context_aux_loss = None
        backbone_output = self.forward_backbone(hidden_states, t, y=y)
        if self.hierarchical_output_mode == "context":
            final_map = (
                backbone_output["final_map"]
                if isinstance(backbone_output, dict)
                else backbone_output
            )
            return map_to_tokens(final_map)
        return self.forward_prediction_head(backbone_output)

    @staticmethod
    def _organized_router_metric_key(key):
        if not key.startswith("router/"):
            return key
        name = key[len("router/") :]

        stage_global_keys = {
            "stage_entropy": "entropy",
            "stage_select_threshold_mean": "threshold_mean",
            "stage_select_warmup_updates": "warmup_updates",
            "stage_selected_count_mean": "selected_count_mean",
            "stage_selected_count_min": "selected_count_min",
            "stage_selected_count_max": "selected_count_max",
            "stage_weight_max_observed": "weight_max_observed",
            "stage_weight_min_observed": "weight_min_observed",
        }
        if name in stage_global_keys:
            return f"router_stage/{stage_global_keys[name]}"
        match = re.match(
            r"stage_(\d+)_(weight|prob|raw_prob|activation|threshold|selected|logit)$",
            name,
        )
        if match:
            resolution, metric = match.groups()
            return f"router_stage/{resolution}_{metric}"

        match = re.match(r"compress_(\d+)_(.+)$", name)
        if match:
            resolution, metric = match.groups()
            return f"router_compression/{resolution}_{metric}"

        match = re.match(r"phase_fold_cmr_(\d+)_(.+)$", name)
        if match:
            resolution, metric = match.groups()
            cmr_keep = {
                "balance_loss",
                "logit_l2_loss",
                "aux_loss",
                "gate_entropy",
                "gate_max_weight",
                "output_norm",
            }
            if (
                metric in cmr_keep
                or metric.endswith("_weight")
                or metric.endswith("_probability")
                or metric.endswith("_selected")
            ):
                return f"router_cmr/{resolution}_{metric}"
            return None

        if name == "aux_loss_total":
            return "router_aux/total_loss"
        match = re.match(r"encoder_depth_(\d+)_(.+)$", name)
        if match:
            resolution, metric = match.groups()
            edr_keep = {
                "selected_depth_mean",
                "ordinal_continue_base_prob",
                "ordinal_continue_deep_prob",
                "ordinal_warmup_active",
                "ordinal_exploration_probability",
                "ordinal_random_route_fraction",
                "ordinal_v3_prior_strength",
                "ordinal_v3_target_shallow_prob",
                "ordinal_v3_target_base_prob",
                "ordinal_v3_target_deep_prob",
                "ordinal_v3_route_prior_loss",
                "ordinal_v3_expected_depth_loss",
                "ordinal_v3_logit_l2_loss",
                "ordinal_v3_aux_loss",
            }
            if (
                metric in edr_keep
                or metric.endswith("_weight")
                or metric.endswith("_prob")
                or metric.endswith("_selected")
                or metric.startswith("integrated_depth_")
            ):
                return f"router_edr/{resolution}_{metric}"
            return None

        match = re.match(r"encoder_mamba_(\d+)_(.+)$", name)
        if match:
            resolution, metric = match.groups()
            if (
                metric.endswith("_weight")
                or metric.endswith("_prob")
                or metric.endswith("_selected")
            ):
                return f"router_mamba_size/encoder_{resolution}_{metric}"
            return None
        match = re.match(r"fusion_mamba_(\d+)_(.+)$", name)
        if match:
            resolution, metric = match.groups()
            if (
                metric.endswith("_weight")
                or metric.endswith("_prob")
                or metric.endswith("_selected")
            ):
                return f"router_fusion_mamba/{resolution}_{metric}"
            return None

        return None

    @classmethod
    def _organize_router_logging_metrics(cls, metrics):
        organized = {}
        for key, value in metrics.items():
            organized_key = cls._organized_router_metric_key(key)
            if organized_key is None:
                continue
            organized[organized_key] = value
        return organized

    def get_training_aux_loss(self):
        aux_losses = [
            loss
            for loss in (
                self.latest_scan_router_aux_loss,
                self.latest_dsde_aux_loss,
                self.latest_dsde_v3_aux_loss,
                self.latest_dsde_v4_aux_loss,
                self.latest_dsde_v5_aux_loss,
                self.latest_integrated_scan_context_aux_loss,
            )
            if loss is not None
        ]
        if not aux_losses:
            return None
        total = aux_losses[0]
        for loss in aux_losses[1:]:
            total = total + loss
        return total

    def get_hierarchy_logging_metrics(self):
        metrics = {
            "hierarchy/enabled": 1.0,
            "hierarchy/window_size": float(self.hierarchy_window_size),
            "hierarchy/stride": float(self.hierarchy_stride),
            "hierarchy/first_layer_stride": float(self.first_layer_stride),
            "hierarchy/stage_depth": float(self.hierarchy_stage_depth),
            "hierarchy/highres_depth": float(self.highres_stage_depth),
            "hierarchy/bottleneck_depth": float(self.bottleneck_stage_depth),
            "hierarchy/downsample_use_premix": float(self.downsample_use_premix),
            "hierarchy/downsample_premix_depth": float(self.downsample_premix_depth),
            "hierarchy/downsample_uses_separable_conv": float(
                self.downsample_conv_type == "separable"
            ),
            "hierarchy/highres_local_conv_depth": float(self.highres_local_conv_depth),
            "hierarchy/highres_local_uses_separable_conv": float(
                self.highres_local_conv_type == "separable"
            ),
            "hierarchy/local_mamba_stage_count": float(
                len(self.local_mamba_stage_resolutions)
            ),
            "hierarchy/num_stages": float(self.latest_hierarchy_stats.get("num_stages", 0)),
            "hierarchy/final_h": float(self.latest_hierarchy_stats.get("final_h", self.fusion_anchor_resolution)),
            "hierarchy/final_w": float(self.latest_hierarchy_stats.get("final_w", self.fusion_anchor_resolution)),
            "hierarchy/reached_global_context": float(
                self.latest_hierarchy_stats.get(
                    "reached_global_context", self.hierarchy_reaches_global_context
                )
            ),
            "fusion/enabled": float(self.use_multiscale_fusion_head),
            "fusion/anchor_resolution": float(self.decoder_anchor_resolution),
            "fusion/bottleneck_resolution": float(self.fusion_anchor_resolution),
            "fusion/stage_dim": float(self.fusion_stage_dim),
            "fusion/block_depth": float(self.fusion_block_depth),
            "fusion/conv_depth": float(self.fusion_conv_depth),
            "fusion/pre_mamba_conv_depth": float(self.fusion_pre_mamba_conv_depth),
            "fusion/post_mamba_conv_depth": float(self.fusion_post_mamba_conv_depth),
            "fusion/anchor_builder_depth": float(self.anchor_builder_depth),
            "fusion/channel_gate_stage_count": float(len(self.fusion_channel_gate_stages)),
            "fusion/selected_stage_count": float(len(self.fusion_selected_stages)),
            "fusion/spatial_gate_enabled": float(self.fusion_use_spatial_gate),
            "fusion/final_skip_refiner_enabled": float(self.final_skip_refiner is not None),
            "fusion/final_skip_refiner_depth": float(self.final_skip_refiner_depth),
            "fusion/final_skip_refiner_uses_separable_conv": float(
                self.final_skip_refiner_conv_type == "separable"
            ),
            "aux4x4/enabled": float(self.aux_4x4_context_adapter is not None),
            "aux4x4/inject_target_decoder_anchor": float(
                self.aux_4x4_inject_target == "decoder_anchor"
            ),
            "aux4x4/inject_target_final_map": float(
                self.aux_4x4_inject_target == "final_map"
            ),
            "aux4x4/context_resolution": float(self.aux_4x4_context_resolution),
            "aux4x4/target_resolution": float(self.aux_4x4_target_resolution),
            "aux4x4/prepool_depth": float(self.aux_4x4_prepool_depth),
            "aux4x4/context_depth": float(self.aux_4x4_context_depth),
            "aux4x4/fusion_depth": float(self.aux_4x4_fusion_depth),
            "aux4x4/use_timestep_gate": float(self.aux_4x4_use_timestep_gate),
            "aux4x4/residual_scale_multiplier_config": float(
                self.aux_4x4_residual_scale_multiplier
            ),
            "head/conv_block_depth": float(self.prediction_head_conv_depth),
            "head/uses_separable_conv": float(self.prediction_head_conv_type == "separable"),
            "router/factorized_top4_enabled": float(self.use_factorized_top4_router),
            "router/mamba_size_enabled": float(self.use_mamba_size_router),
            "router/encoder_mamba_depth_enabled": float(
                self.use_encoder_mamba_depth_router
            ),
            "router/encoder_mamba_depth_v2_enabled": float(
                self.use_encoder_mamba_depth_router_v2
            ),
            "router/encoder_mamba_depth_v3_enabled": float(
                self.use_encoder_mamba_depth_router_v3
            ),
            "router/encoder_mamba_depth_v4_enabled": float(
                self.use_encoder_mamba_depth_router_v4
            ),
            "router/encoder_mamba_depth_prefix_efficient": float(
                self.use_encoder_mamba_depth_router_prefix_efficient
            ),
            "router/encoder_mamba_depth_v4_balance_loss_weight": float(
                self.encoder_mamba_depth_router_v4_balance_loss_weight
            ),
            "router/encoder_mamba_depth_v2_hidden_dim": float(
                self.encoder_mamba_depth_router_v2_hidden_dim
            ),
            "router/encoder_mamba_depth_v2_channel_residual_scale": float(
                self.encoder_mamba_depth_router_v2_channel_residual_scale
            ),
            "router/encoder_mamba_depth_v2_warmup_steps": float(
                self.encoder_mamba_depth_router_v2_warmup_steps
            ),
            "router/encoder_mamba_depth_v2_exploration_prob": float(
                self.encoder_mamba_depth_router_v2_exploration_prob
            ),
            "router/encoder_mamba_depth_v2_exploration_decay_steps": float(
                self.encoder_mamba_depth_router_v2_exploration_decay_steps
            ),
            "router/encoder_mamba_depth_v3_prior_alpha": float(
                self.encoder_mamba_depth_router_v3_prior_alpha
            ),
            "router/encoder_mamba_depth_v3_prior_alpha_end": float(
                self.encoder_mamba_depth_router_v3_prior_alpha_end
            ),
            "router/encoder_mamba_depth_v3_prior_decay_steps": float(
                self.encoder_mamba_depth_router_v3_prior_decay_steps
            ),
            "router/encoder_mamba_depth_v3_prior_temperature": float(
                self.encoder_mamba_depth_router_v3_prior_temperature
            ),
            "router/encoder_mamba_depth_v3_logit_limit": float(
                self.encoder_mamba_depth_router_v3_logit_limit
            ),
            "router/encoder_mamba_depth_v3_route_loss_weight": float(
                self.encoder_mamba_depth_router_v3_route_loss_weight
            ),
            "router/encoder_mamba_depth_v3_depth_loss_weight": float(
                self.encoder_mamba_depth_router_v3_depth_loss_weight
            ),
            "router/encoder_mamba_depth_v3_logit_l2_weight": float(
                self.encoder_mamba_depth_router_v3_logit_l2_weight
            ),
            "router/encoder_mamba_depth_top_k": float(
                self.encoder_mamba_depth_router_top_k
            ),
            "router/encoder_mamba_depth_stage_count": float(
                len(self.encoder_mamba_depth_router_stages)
            ),
            "router/mamba_size_top_k": float(self.mamba_size_router_top_k),
            "router/mamba_size_weight_mode_selection": float(
                self.mamba_size_router_weight_mode == "selection"
            ),
            "router/compression_enabled": float(self.use_compression_router),
            "router/phase_fold_cmr_enabled": float(self.use_phase_fold_cmr),
            "router/phase_fold_cmr_stage_count": float(
                len(self.phase_fold_cmr_stages)
            ),
            "router/phase_fold_cmr_temperature": float(
                self.phase_fold_cmr_temperature
            ),
            "router/phase_fold_cmr_hard_routing": float(
                self.phase_fold_cmr_routing_mode
                in {"hard", "top1", "top_1", "straight_through"}
            ),
            "router/phase_fold_cmr_balance_loss_weight": float(
                self.phase_fold_cmr_balance_loss_weight
            ),
            "router/phase_fold_cmr_logit_l2_weight": float(
                self.phase_fold_cmr_logit_l2_weight
            ),
            "router/phase_fold_cmr_use_feature_stats": float(
                self.phase_fold_cmr_use_feature_stats
            ),
            "router/phase_fold_cmr_warmup_steps": float(
                self.phase_fold_cmr_warmup_steps
            ),
            "router/phase_fold_cmr_expert_uses_separable_conv": float(
                self.phase_fold_cmr_expert_conv_type == "separable"
            ),
            "router/integrated_controller_enabled": float(
                self.use_integrated_router_controller
            ),
            "router/integrated_controller_stage_top_k": float(
                self.integrated_controller_stage_top_k
            ),
            "router/integrated_controller_stage_select_mode_adaptive": float(
                self.integrated_controller_stage_select_mode
                in {
                    "adaptive",
                    "adaptive_topk",
                    "relu",
                    "threshold",
                    "sigmoid",
                    "independent",
                }
            ),
            "router/integrated_controller_stage_select_mode_relu": float(
                self.integrated_controller_stage_select_mode == "relu"
            ),
            "router/integrated_controller_stage_select_threshold": float(
                self.integrated_controller_stage_select_threshold_value
            ),
            "router/integrated_controller_stage_select_threshold_margin": float(
                self.integrated_controller_stage_select_threshold_margin
            ),
            "router/integrated_controller_stage_select_warmup_steps": float(
                self.integrated_controller_stage_select_warmup_steps
            ),
            "router/integrated_controller_stage_select_warmup_min_selected": float(
                self.integrated_controller_stage_select_warmup_min_selected
            ),
            "router/integrated_controller_stage_select_warmup_threshold_margin": float(
                self.integrated_controller_stage_select_warmup_threshold_margin
            ),
            "router/integrated_controller_stage_use_scale_prior_context": float(
                self.integrated_controller_stage_use_scale_prior_context
            ),
            "router/integrated_controller_stage_select_threshold_prob_mean": float(
                self.integrated_controller_stage_select_threshold_mode
                == "cumulative_prob_mean"
            ),
            "router/integrated_controller_stage_select_threshold_cumulative_prob_mean": float(
                self.integrated_controller_stage_select_threshold_mode
                == "cumulative_prob_mean"
            ),
            "router/integrated_controller_stage_min_selected": float(
                self.integrated_controller_stage_min_selected
            ),
            "router/integrated_controller_stage_balance_batch": float(
                self.integrated_controller_stage_balance_mode
                in {"batch", "balanced", "balance"}
            ),
            "router/integrated_controller_stage_balance_batch_center": float(
                self.integrated_controller_stage_balance_mode == "batch_center"
            ),
            "router/integrated_controller_stage_balance_logit_center": float(
                self.integrated_controller_stage_balance_mode == "logit_center"
            ),
            "router/integrated_controller_channel_gate": float(
                self.integrated_controller_use_channel_gate
            ),
            "router/integrated_controller_channel_gate_scale": float(
                self.integrated_controller_channel_gate_scale
            ),
            "router/include_anchor": float(self.include_anchor_in_stage_router),
            "router/routed_stage_count": float(self.routed_stage_count),
            "router/stage_top_k": float(self.stage_router_top_k),
            "router/stage_weight_mode_equal_selection": float(
                self.stage_router_weight_mode == "equal_selection"
            ),
            "router/stage_weight_floor": float(self.stage_router_weight_floor),
            "router/stage_max_weight": float(
                0.0
                if self.stage_router_max_weight is None
                else self.stage_router_max_weight
            ),
            "router_dsde/enabled": float(self.use_dsde_router),
            "router_dsde/stage_count": float(len(self.dsde_stages)),
            "router_dsde/gamma": float(self.dsde_gamma),
            "router_dsde/warmup_steps": float(self.dsde_warmup_steps),
            "router_dsde/balance_loss_weight": float(self.dsde_balance_loss_weight),
            "router_dsde/random_experts": float(self.dsde_random_experts),
            "router_dsde/sparse_execute": float(self.dsde_sparse_execute),
            "router_dsde_v2/enabled": float(self.use_dsde_v2_delta_modulation),
            "router_dsde_v2/stage_count": float(len(self.dsde_v2_stages)),
            "router_dsde_v2/gamma": float(self.dsde_v2_gamma),
            "router_dsde_v2/warmup_steps": float(self.dsde_v2_warmup_steps),
            "router_dsde_v3/enabled": float(self.use_dsde_v3_dynamics_router),
            "router_dsde_v3/stage_count": float(len(self.dsde_v3_stages)),
            "router_dsde_v3/warmup_steps": float(self.dsde_v3_warmup_steps),
            "router_dsde_v3/balance_loss_weight": float(
                self.dsde_v3_balance_loss_weight
            ),
            "router_dsde_v3/delta_residual_gamma": float(
                self.dsde_v3_delta_residual_gamma
            ),
            "router_dsde_v3/bc_residual_scale": float(
                self.dsde_v3_bc_residual_scale
            ),
            "router_dsde_v4/enabled": float(
                self.use_dsde_v4_normalized_dynamics_router
            ),
            "router_dsde_v4/stage_count": float(len(self.dsde_v4_stages)),
            "router_dsde_v4/warmup_steps": float(self.dsde_v4_warmup_steps),
            "router_dsde_v4/balance_loss_weight": float(
                self.dsde_v4_balance_loss_weight
            ),
            "router_dsde_v4/max_delta": float(self.dsde_v4_max_delta),
            "router_dsde_v4/max_bc_offset": float(self.dsde_v4_max_bc_offset),
            "router_dsde_v4/delta_scale_init": float(
                self.dsde_v4_delta_scale_init
            ),
            "router_dsde_v4/bc_scale_init": float(self.dsde_v4_bc_scale_init),
            "router_dsde_v4/time_scale_strength": float(
                self.dsde_v4_time_scale_strength
            ),
            "router_dsde_v4/load_bias_strength": float(
                self.dsde_v4_load_bias_strength
            ),
            "router_dsde_v5/enabled": float(
                self.use_dsde_v5_centered_dynamics_router
            ),
            "router_dsde_v5/stage_count": float(len(self.dsde_v5_stages)),
            "router_dsde_v5/warmup_steps": float(self.dsde_v5_warmup_steps),
            "router_dsde_v5/balance_loss_weight": float(
                self.dsde_v5_balance_loss_weight
            ),
            "router_dsde_v5/max_delta_center": float(
                self.dsde_v5_max_delta_center
            ),
            "router_dsde_v5/max_delta_width": float(self.dsde_v5_max_delta_width),
            "router_dsde_v5/max_bc_center": float(self.dsde_v5_max_bc_center),
            "router_dsde_v5/max_bc_width": float(self.dsde_v5_max_bc_width),
            "router_dsde_v5/width_scale_init": float(
                self.dsde_v5_width_scale_init
            ),
            "router_dsde_v5/time_scale_strength": float(
                self.dsde_v5_time_scale_strength
            ),
            "router_dsde_v5/load_bias_strength": float(
                self.dsde_v5_load_bias_strength
            ),
            "integrated_routing_v1/enabled": float(
                self.use_integrated_scan_context_router_v1
            ),
            "integrated_routing_v1/v2_enabled": float(
                self.use_integrated_scan_context_router_v2
            ),
            "integrated_routing_v1/stage_count": float(
                len(self.integrated_scan_context_stages)
            ),
            "integrated_routing_v1/context_mode_residual_bias": float(
                self.integrated_scan_context_context_mode == "residual_bias"
            ),
            "integrated_routing_v1/context_bias_scale": float(
                self.integrated_scan_context_context_bias_scale
            ),
            "integrated_routing_v1/context_warmup_steps": float(
                self.integrated_scan_context_context_warmup_steps
            ),
            "integrated_routing_v1/stage_role_prior_strength": float(
                self.integrated_scan_context_stage_role_prior_strength
            ),
            "integrated_routing_v1/alignment_loss_weight": float(
                self.integrated_scan_context_alignment_loss_weight
            ),
            "integrated_routing_v1/alignment_warmup_steps": float(
                self.integrated_scan_context_alignment_warmup_steps
            ),
            "dynamic_bottleneck/enabled": float(self.use_dynamic_bottleneck),
            "dynamic_bottleneck/candidate_count": float(
                len(self.dynamic_bottleneck_candidates)
            ),
        }
        for resolution in self.dsde_stages:
            metrics[f"router_dsde/stage_{resolution}"] = 1.0
            metrics[f"router_dsde/stage_{resolution}_num_blocks"] = float(
                self.dsde_num_blocks_by_resolution.get(int(resolution), 0)
            )
        for resolution in self.dsde_v2_stages:
            metrics[f"router_dsde_v2/stage_{resolution}"] = 1.0
        for resolution in self.dsde_v3_stages:
            metrics[f"router_dsde_v3/stage_{resolution}"] = 1.0
        for resolution in self.dsde_v4_stages:
            metrics[f"router_dsde_v4/stage_{resolution}"] = 1.0
        for resolution in self.dsde_v5_stages:
            metrics[f"router_dsde_v5/stage_{resolution}"] = 1.0
        for resolution in self.integrated_scan_context_stages:
            metrics[f"integrated_routing_v1/stage_{resolution}"] = 1.0
        for resolution in self.dynamic_bottleneck_candidates:
            metrics[f"dynamic_bottleneck/candidate_{resolution}"] = 1.0
        for resolution in self.fusion_selected_stages:
            metrics[f"fusion/selected_stage_{resolution}"] = 1.0
            if resolution == self.decoder_anchor_resolution:
                stage_depth = self.anchor_builder_stage_depth
            else:
                stage_depth = self.decoder_stage_depths.get(
                    resolution, self.fusion_block_depth
                )
            metrics[f"fusion/stage_{resolution}_depth"] = float(stage_depth)
            stage_dim = self.decoder_stage_dims.get(
                resolution, self.decoder_stage_dims[self.decoder_anchor_resolution]
            )
            metrics[f"fusion/stage_{resolution}_dim"] = float(stage_dim)
            metrics[f"fusion/stage_{resolution}_content_channel_gate"] = float(
                resolution in self.fusion_channel_gate_stages
            )
        if self.latest_backbone_stats:
            for key, value in self.latest_backbone_stats.items():
                metrics[f"backbone/{key}"] = float(value)
        if self.latest_router_aux_loss is not None:
            metrics["router/aux_loss_total"] = float(
                self.latest_router_aux_loss.detach()
            )
        if self.latest_scan_router_aux_loss is not None:
            metrics["router_scan/aux_loss_total"] = float(
                self.latest_scan_router_aux_loss.detach()
            )
        if self.latest_dsde_aux_loss is not None:
            metrics["router_dsde/aux_loss_total"] = float(
                self.latest_dsde_aux_loss.detach()
            )
        if self.latest_dsde_v3_aux_loss is not None:
            metrics["router_dsde_v3/aux_loss_total"] = float(
                self.latest_dsde_v3_aux_loss.detach()
            )
        if self.latest_dsde_v4_aux_loss is not None:
            metrics["router_dsde_v4/aux_loss_total"] = float(
                self.latest_dsde_v4_aux_loss.detach()
            )
        if self.latest_dsde_v5_aux_loss is not None:
            metrics["router_dsde_v5/aux_loss_total"] = float(
                self.latest_dsde_v5_aux_loss.detach()
            )
        if self.latest_integrated_scan_context_aux_loss is not None:
            metrics["integrated_routing_v1/aux_loss_total"] = float(
                self.latest_integrated_scan_context_aux_loss.detach()
            )
        if self.latest_fusion_stats:
            for resolution, value in self.latest_fusion_stats.get("stage_gate_means", {}).items():
                metrics[f"fusion/stage_{resolution}_gate_mean"] = float(value)
            for resolution, value in self.latest_fusion_stats.get("stage_gate_stds", {}).items():
                metrics[f"fusion/stage_{resolution}_gate_std"] = float(value)
            final_skip_metrics = self.latest_fusion_stats.get("final_skip_refiner_metrics", {})
            if "gate_mean" in final_skip_metrics:
                metrics["fusion/final_skip_refiner_gate_mean"] = float(
                    final_skip_metrics["gate_mean"]
                )
            if "gate_std" in final_skip_metrics:
                metrics["fusion/final_skip_refiner_gate_std"] = float(
                    final_skip_metrics["gate_std"]
                )
            aux_4x4_metrics = self.latest_fusion_stats.get(
                "aux_4x4_context_metrics", {}
            )
            for key, value in aux_4x4_metrics.items():
                metrics[f"aux4x4/{key}"] = float(value)
        if self.latest_factorized_router_stats:
            stage_router = self.latest_factorized_router_stats.get("stage_router", {})
            if "entropy" in stage_router:
                metrics["router/stage_entropy"] = float(stage_router["entropy"])
            if "stage_select_threshold_mean" in stage_router:
                metrics["router/stage_select_threshold_mean"] = float(
                    stage_router["stage_select_threshold_mean"]
                )
            if "stage_select_warmup_updates" in stage_router:
                metrics["router/stage_select_warmup_updates"] = float(
                    stage_router["stage_select_warmup_updates"]
                )
            if "selected_count_mean" in stage_router:
                metrics["router/stage_selected_count_mean"] = float(
                    stage_router["selected_count_mean"]
                )
            if "selected_count_min" in stage_router:
                metrics["router/stage_selected_count_min"] = float(
                    stage_router["selected_count_min"]
                )
            if "selected_count_max" in stage_router:
                metrics["router/stage_selected_count_max"] = float(
                    stage_router["selected_count_max"]
                )
            if "max_weight" in stage_router:
                metrics["router/stage_weight_max_observed"] = float(
                    stage_router["max_weight"]
                )
            if "min_weight" in stage_router:
                metrics["router/stage_weight_min_observed"] = float(
                    stage_router["min_weight"]
                )
            for resolution, value in stage_router.get("weights", {}).items():
                metrics[f"router/stage_{resolution}_weight"] = float(value)
            for resolution, value in stage_router.get("probabilities", {}).items():
                metrics[f"router/stage_{resolution}_prob"] = float(value)
            for resolution, value in stage_router.get("raw_probabilities", {}).items():
                metrics[f"router/stage_{resolution}_raw_prob"] = float(value)
            for resolution, value in stage_router.get("activations", {}).items():
                metrics[f"router/stage_{resolution}_activation"] = float(value)
            for resolution, value in stage_router.get("thresholds", {}).items():
                metrics[f"router/stage_{resolution}_threshold"] = float(value)
            for resolution, value in stage_router.get("selected_fractions", {}).items():
                metrics[f"router/stage_{resolution}_selected"] = float(value)
            for resolution, value in stage_router.get("logits", {}).items():
                metrics[f"router/stage_{resolution}_logit"] = float(value)
            for resolution, value in stage_router.get("dynamic_selected_fractions", {}).items():
                metrics[f"dynamic_bottleneck/stage_{resolution}_selected"] = float(value)
            for resolution, value in stage_router.get("dynamic_bottleneck_fractions", {}).items():
                metrics[f"dynamic_bottleneck/resolution_{resolution}_fraction"] = float(value)
            if "dynamic_selected_count_mean" in stage_router:
                metrics["dynamic_bottleneck/selected_count_mean"] = float(
                    stage_router["dynamic_selected_count_mean"]
                )
            for compression_stats in self.latest_factorized_router_stats.get(
                "compression_metrics", []
            ):
                resolution = compression_stats.get("output_resolution")
                if resolution is None:
                    continue
                if compression_stats.get("uses_phase_fold_cmr", 0.0):
                    for key, value in compression_stats.items():
                        if str(key).startswith("_"):
                            continue
                        if isinstance(value, torch.Tensor) and value.numel() == 1:
                            value = value.detach()
                        if isinstance(value, (int, float)) or (
                            isinstance(value, torch.Tensor) and value.numel() == 1
                        ):
                            metrics[f"router/phase_fold_cmr_{resolution}_{key}"] = float(value)
                    continue
                if "stride0_weight" in compression_stats:
                    metrics[f"router/compress_{resolution}_stride0"] = float(
                        compression_stats["stride0_weight"]
                    )
                if "stride1_weight" in compression_stats:
                    metrics[f"router/compress_{resolution}_stride1"] = float(
                        compression_stats["stride1_weight"]
                    )
                if "stride2_weight" in compression_stats:
                    metrics[f"router/compress_{resolution}_stride2"] = float(
                        compression_stats["stride2_weight"]
                    )
                for key, value in compression_stats.items():
                    if not str(key).startswith("integrated_"):
                        continue
                    metrics[f"router/compress_{resolution}_{key}"] = float(value)
        for stage_stats in self.latest_hierarchy_stats.get("stage_metrics", []):
            resolution = stage_stats.get("resolution")
            if resolution is None:
                continue
            if "preset_weights" in stage_stats:
                for preset_name, value in stage_stats["preset_weights"].items():
                    metrics[f"router/encoder_mamba_{resolution}_{preset_name}_weight"] = float(value)
                for preset_name, value in stage_stats.get("preset_probabilities", {}).items():
                    metrics[f"router/encoder_mamba_{resolution}_{preset_name}_prob"] = float(value)
                for preset_name, value in stage_stats.get("preset_selected_fractions", {}).items():
                    metrics[f"router/encoder_mamba_{resolution}_{preset_name}_selected"] = float(value)
            if "depth_weights" in stage_stats:
                metrics[f"router/encoder_depth_{resolution}_selected_depth_mean"] = float(
                    stage_stats.get("selected_depth_mean", 0.0)
                )
                for depth_name, value in stage_stats["depth_weights"].items():
                    metrics[f"router/encoder_depth_{resolution}_{depth_name}_weight"] = float(value)
                for depth_name, value in stage_stats.get("depth_probabilities", {}).items():
                    metrics[f"router/encoder_depth_{resolution}_{depth_name}_prob"] = float(value)
                for depth_name, value in stage_stats.get("depth_selected_fractions", {}).items():
                    metrics[f"router/encoder_depth_{resolution}_{depth_name}_selected"] = float(value)
                for depth_name, value in stage_stats.get("depth_branch_depths", {}).items():
                    metrics[f"router/encoder_depth_{resolution}_{depth_name}_depth"] = float(value)
                for key, value in stage_stats.items():
                    if not str(key).startswith(
                        ("integrated_depth_", "ordinal_")
                    ):
                        continue
                    metrics[f"router/encoder_depth_{resolution}_{key}"] = float(value)
            if stage_stats.get("uses_scan_type_router", 0.0):
                for key, value in stage_stats.items():
                    key = str(key)
                    if key.startswith("_"):
                        continue
                    if key in {"resolution", "uses_scan_type_router"}:
                        continue
                    if not (
                        key.startswith("scan_router_")
                        or key.startswith("scan_")
                    ):
                        continue
                    if isinstance(value, torch.Tensor) and value.numel() == 1:
                        value = value.detach()
                    if isinstance(value, (int, float)) or (
                        isinstance(value, torch.Tensor) and value.numel() == 1
                    ):
                        metrics[f"router_scan/{resolution}_{key}"] = float(value)
            if stage_stats.get("uses_dsde_router", 0.0):
                for key, value in stage_stats.items():
                    key = str(key)
                    if key.startswith("_"):
                        continue
                    if key in {"resolution", "uses_dsde_router"}:
                        continue
                    if not key.startswith("dsde_"):
                        continue
                    if isinstance(value, torch.Tensor) and value.numel() == 1:
                        value = value.detach()
                    if isinstance(value, (int, float)) or (
                        isinstance(value, torch.Tensor) and value.numel() == 1
                    ):
                        metrics[f"router_dsde/{resolution}_{key}"] = float(value)
            if stage_stats.get("uses_dsde_v2_delta_modulation", 0.0):
                for key, value in stage_stats.items():
                    key = str(key)
                    if key.startswith("_"):
                        continue
                    if key in {"resolution", "uses_dsde_v2_delta_modulation"}:
                        continue
                    if not key.startswith("dsde_v2_"):
                        continue
                    if isinstance(value, torch.Tensor) and value.numel() == 1:
                        value = value.detach()
                    if isinstance(value, (int, float)) or (
                        isinstance(value, torch.Tensor) and value.numel() == 1
                    ):
                        metrics[f"router_dsde_v2/{resolution}_{key}"] = float(value)
            if stage_stats.get("uses_dsde_v3_dynamics_router", 0.0):
                for key, value in stage_stats.items():
                    key = str(key)
                    if key.startswith("_"):
                        continue
                    if key in {"resolution", "uses_dsde_v3_dynamics_router"}:
                        continue
                    if not key.startswith("dsde_v3_"):
                        continue
                    if isinstance(value, torch.Tensor) and value.numel() == 1:
                        value = value.detach()
                    if isinstance(value, (int, float)) or (
                        isinstance(value, torch.Tensor) and value.numel() == 1
                    ):
                        metric_name = (
                            key[len("dsde_v3_") :]
                            if key.startswith("dsde_v3_")
                            else key
                        )
                        metrics[
                            f"router_dsde_v3/stage_{resolution}/{metric_name}"
                        ] = float(value)
            if stage_stats.get("uses_dsde_v4_dynamics_router", 0.0):
                for key, value in stage_stats.items():
                    key = str(key)
                    if key.startswith("_"):
                        continue
                    if key in {"resolution", "uses_dsde_v4_dynamics_router"}:
                        continue
                    if not key.startswith("dsde_v4_"):
                        continue
                    if isinstance(value, torch.Tensor) and value.numel() == 1:
                        value = value.detach()
                    if isinstance(value, (int, float)) or (
                        isinstance(value, torch.Tensor) and value.numel() == 1
                    ):
                        metric_name = (
                            key[len("dsde_v4_") :]
                            if key.startswith("dsde_v4_")
                            else key
                        )
                        metrics[
                            f"router_dsde_v4/stage_{resolution}/{metric_name}"
                        ] = float(value)
            if stage_stats.get("uses_dsde_v5_dynamics_router", 0.0):
                for key, value in stage_stats.items():
                    key = str(key)
                    if key.startswith("_"):
                        continue
                    if key in {"resolution", "uses_dsde_v5_dynamics_router"}:
                        continue
                    if not key.startswith("dsde_v5_"):
                        continue
                    if isinstance(value, torch.Tensor) and value.numel() == 1:
                        value = value.detach()
                    if isinstance(value, (int, float)) or (
                        isinstance(value, torch.Tensor) and value.numel() == 1
                    ):
                        metric_name = (
                            key[len("dsde_v5_") :]
                            if key.startswith("dsde_v5_")
                            else key
                        )
                        metrics[
                            f"router_dsde_v5/stage_{resolution}/{metric_name}"
                        ] = float(value)
        for stage_stats in self.latest_fusion_stats.get("decoder_stage_metrics", []):
            resolution = stage_stats.get("resolution")
            if resolution is None or "preset_weights" not in stage_stats:
                continue
            for preset_name, value in stage_stats["preset_weights"].items():
                metrics[f"router/fusion_mamba_{resolution}_{preset_name}_weight"] = float(value)
            for preset_name, value in stage_stats.get("preset_probabilities", {}).items():
                metrics[f"router/fusion_mamba_{resolution}_{preset_name}_prob"] = float(value)
            for preset_name, value in stage_stats.get("preset_selected_fractions", {}).items():
                metrics[f"router/fusion_mamba_{resolution}_{preset_name}_selected"] = float(value)
        return self._organize_router_logging_metrics(metrics)

    def set_fusion_runtime_overrides(
        self,
        *,
        disabled_stage_resolutions=None,
        force_stage_gate_values=None,
        gate_floor=None,
    ):
        self.disabled_stage_resolutions = {
            int(resolution) for resolution in (disabled_stage_resolutions or [])
        }
        self.force_stage_gate_values = (
            {}
            if force_stage_gate_values is None
            else {
                int(resolution): float(value)
                for resolution, value in force_stage_gate_values.items()
            }
        )
        self.gate_floor = None if gate_floor is None else float(gate_floor)

    def clear_fusion_runtime_overrides(self):
        self.set_fusion_runtime_overrides()

    def get_fusion_runtime_overrides(self):
        return {
            "disabled_stage_resolutions": sorted(self.disabled_stage_resolutions),
            "force_stage_gate_values": dict(self.force_stage_gate_values),
            "gate_floor": self.gate_floor,
        }

    def load_state_dict(self, state_dict, strict=True):
        remapped_state_dict = dict(state_dict)
        if self.anchor_builder is not None and not any(
            key.startswith("anchor_builder.") for key in remapped_state_dict.keys()
        ):
            remapped = {}
            for key, value in remapped_state_dict.items():
                match = re.match(r"decoder_stages\.(\d+)\.(.+)", key)
                if match is None:
                    remapped[key] = value
                    continue

                stage_idx = int(match.group(1))
                suffix = match.group(2)
                if stage_idx == 0:
                    remapped[f"anchor_builder.{suffix}"] = value
                else:
                    remapped[f"decoder_stages.{stage_idx - 1}.{suffix}"] = value
            remapped_state_dict = remapped
        current_state_dict = super().state_dict()
        for key in list(remapped_state_dict.keys()):
            if key.startswith(
                "integrated_router_controller.prior_probability_running_"
            ):
                remapped_state_dict.pop(key)
        for key, value in current_state_dict.items():
            if key in remapped_state_dict:
                continue
            if (
                "absolute_pos_embed.pos_embed" in key
                or "child_pos_embed.pos_embed" in key
                or key.startswith(
                    "integrated_router_controller.stage_probability_running_"
                )
                or key == "integrated_router_controller.stage_selection_warmup_updates"
                or key.startswith(
                    "integrated_router_controller.compression_stage_selection_proj."
                )
                or key.startswith(
                    "integrated_router_controller.encoder_depth_stage_selection_proj."
                )
            ):
                remapped_state_dict[key] = value
        return super().load_state_dict(remapped_state_dict, strict=strict)

