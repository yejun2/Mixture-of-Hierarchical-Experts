"""Fixed-route decoder execution shared by MoH graph runners and benchmarks."""

import torch


@torch.inference_mode()
def run_static_dynamic_decoder_route(model, route, decoder_inputs):
    # The backbone imports moh_cuda; resolve its tensor helpers at call time.
    from model_hierarchy_hybrid import (
        RMSNorm, layer_norm_fn, map_to_tokens, rms_norm_fn, tokens_to_map,
    )

    bottleneck_map = decoder_inputs["bottleneck_map"]
    skip_maps = decoder_inputs["skip_maps"]
    c = decoder_inputs["condition"]
    decoder_text = decoder_inputs["decoder_text"]
    stage_router_weights = decoder_inputs["stage_router_weights"]
    decoder_stage_stats = []
    decoder_map, start_resolution = model._start_decoder_from_dynamic_bottleneck(
        int(route), skip_maps, stage_router_weights, c, decoder_text, decoder_stage_stats,
    )
    for resolution in model.decoder_stage_resolutions:
        if resolution <= start_resolution:
            continue
        decoder_map, _ = model._apply_decoder_stage(
            resolution, decoder_map, skip_maps.get(resolution), c, decoder_text,
            stage_router_weight=stage_router_weights.get(resolution),
        )
    final_tokens = map_to_tokens(decoder_map)
    if not model.fused_add_norm:
        final_tokens = model.norm_f(final_tokens.to(dtype=model.norm_f.weight.dtype))
    else:
        fused_norm = rms_norm_fn if isinstance(model.norm_f, RMSNorm) else layer_norm_fn
        final_tokens = fused_norm(
            final_tokens, model.norm_f.weight, model.norm_f.bias, eps=model.norm_f.eps,
            residual=None, prenorm=False, residual_in_fp32=False,
        )
    final_map = tokens_to_map(final_tokens, decoder_map.shape[1:3])
    return model.forward_prediction_head({
        "final_map": final_map,
        "bottleneck_map": bottleneck_map,
        "skip_maps": skip_maps,
        "condition": c,
        "stage_router_weights": stage_router_weights,
    })
