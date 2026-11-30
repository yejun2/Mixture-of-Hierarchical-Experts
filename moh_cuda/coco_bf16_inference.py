"""COCO BF16 inference with native arithmetic and dynamic compression routing."""

import math

import torch

from .bf16_inference import BF16Batch1Inference


class BF16COCOBatch1Inference:
    """Segmented CUDA graphs for the supplied COCO EMA architecture.

    Caption projection, fixed-depth Mamba processors, and the fixed decoder
    retain native BF16 autocast arithmetic. Each CMR router selects its current
    input's branch between graph replays. Caption buffers are refreshed on every
    call, including the raw caption consumed by decoder cross-attention.

    Shapes, dtypes, device, weights and execution settings must remain fixed.
    Use one stream at a time; returned tensors own their storage. Graph capture
    is a setup cost and is excluded from steady-state benchmarks.
    """

    _capture = BF16Batch1Inference._capture

    @torch.inference_mode()
    def __init__(self, model, example_x, example_t, example_y):
        if model.training or not model.has_text:
            raise ValueError("COCO graphs require an eval-mode text-conditioned model")
        if not example_x.is_cuda or example_x.shape[0] != 1:
            raise ValueError("COCO graphs require CUDA batch size one")
        if example_t.shape != (1,) or example_t.device != example_x.device:
            raise ValueError("example_t must have shape [1] on the input CUDA device")
        if (example_y is None or example_y.ndim != 3 or example_y.shape[0] != 1
                or example_y.device != example_x.device or not example_y.is_floating_point()):
            raise ValueError("COCO graphs require a CUDA caption tensor [1, tokens, features]")
        if model.integrated_router_controller is not None or model.stage_contribution_router is not None:
            raise ValueError("COCO graphs support local compression routers without a stage controller")
        if model.use_dynamic_bottleneck or model.anchor_builder is not None or model.aux_4x4_context_adapter is not None:
            raise ValueError("COCO graphs require the supplied fixed decoder without auxiliary adapters")
        if model.t_embedder.__class__.__name__ != "TimestepEmbedder":
            raise ValueError("Unsupported timestep embedder")

        self.model, self.device = model, example_x.device
        self.static_x, self.static_t, self.static_y = [v.detach().clone() for v in (example_x, example_t, example_y)]
        self.specs, self.processors = [], []
        for layout, downsampler in zip(model.hierarchy_stage_layout, model.downsamplers):
            resolution = int(layout["output_resolution"][0])
            if downsampler.__class__.__name__ != "RoutedCompressionDownsample2d":
                raise ValueError("COCO graphs require local RoutedCompressionDownsample2d routers")
            self.specs.append(("cmr", downsampler, resolution, model.hierarchy_stage_depth))
            self.processors.append(model.encoder_processors[str(resolution)]
                                   if resolution > model.fusion_anchor_resolution else model.bottleneck_processor)
        if not self.specs:
            raise ValueError("COCO graphs require compression stages")
        for processor in [model.highres_processor, *self.processors, model.decoder_anchor_processor]:
            if processor is None or processor.__class__.__name__ != "MapMambaResidualProcessor":
                raise ValueError("COCO graphs require fixed-depth MapMambaResidualProcessor stages")
            if any(getattr(processor, name, None) is not None for name in
                   ("dsde_v2_controller", "dsde_v3_controller", "dsde_v4_controller", "dsde_v5_controller")):
                raise ValueError("COCO graphs do not support state-dependent processor controllers")
        for module in model.modules():
            if hasattr(module, "collect_runtime_stats"):
                module.collect_runtime_stats = False
            if hasattr(module, "use_fused_groupnorm_gelu"):
                module.use_fused_groupnorm_gelu = False
        embedder = model.t_embedder
        half = embedder.frequency_embedding_size // 2
        self.timestep_frequencies = torch.exp(
            -math.log(10000) * torch.arange(0, half, dtype=embedder.dtype) / half
        ).to(self.device)
        self.routes = (int(model.decoder_anchor_resolution),)
        self.last_encoder_routes, self.last_decoder_route = (), None

        with torch.cuda.device(self.device):
            self.prefix_graph, front = self._capture(self._front)
            context, self.condition, self.encoder_text, self.timestep_condition, logits, route_id = front
            self.contexts, self.logits, self.route_ids = [context], [logits], [route_id]
            self.channel_gates = [None] * len(self.specs)
            self.skip_maps = {model.patch_side_len: context}
            self.scratch_pool = torch.cuda.graph_pool_handle()
            self.encoder_graphs = []
            for index, (_, processor, resolution, _) in enumerate(self.specs):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    value = self._branch(index, 1)
                    value = self.processors[index](value, self.condition, text=self.encoder_text)[0]
                output = value.detach().clone()
                self.contexts.append(output)
                if resolution in model.required_skip_resolutions or resolution == model.fusion_anchor_resolution:
                    self.skip_maps[resolution] = output
                if index + 1 < len(self.specs):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = self.specs[index + 1][1].router(self.condition, output)
                    self.logits.append(logits.detach().clone())
                    self.route_ids.append(logits.argmax(-1))
                bank = []
                for branch in range(len(processor.premix_branches)):
                    graph, _ = self._capture(lambda i=index, b=branch: self._encoder_segment(i, b),
                                             pool=self.scratch_pool)
                    bank.append(graph)
                self.encoder_graphs.append(bank)
            self.decoder_inputs = {"bottleneck_map": self.contexts[-1], "skip_maps": self.skip_maps,
                                   "condition": self.condition, "decoder_text": self.static_y,
                                   "stage_router_weights": {}}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                self.output = torch.empty_like(self._decode(model, self.routes[0], self.decoder_inputs))
            graph, _ = self._capture(lambda: self.output.copy_(self._decode(model, self.routes[0], self.decoder_inputs)),
                                     pool=self.scratch_pool)
            self.decoder_graphs = [graph]
            torch.cuda.synchronize(self.device)

    def _front(self):
        from model_hierarchy_hybrid import tokens_to_map
        model = self.model
        tokens = model.x_embedder(self.static_x)
        timestep = (self.static_t * 1000.0).to(tokens)
        args = timestep[:, None].float() * self.timestep_frequencies[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if model.t_embedder.frequency_embedding_size % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        timestep_condition = model.t_embedder.mlp(embedding.to(dtype=model.t_embedder.dtype))
        text = model.y_embedder(self.static_y)
        condition = timestep_condition + text.mean(dim=1)
        if model.pos_embed is not None:
            tokens = tokens + model.pos_embed
        context = model.highres_local_stem(tokens_to_map(tokens, model.hierarchy_input_size))
        context = model.highres_processor(context, condition, text=text)[0]
        logits = self.specs[0][1].router(condition, context)
        return context, condition, text, timestep_condition, logits, logits.argmax(-1)

    def _branch(self, index, branch):
        probabilities = torch.softmax(self.logits[index], dim=-1)
        probability = probabilities[:, branch]
        weight = (1.0 + probability) - probability.detach()
        return self.specs[index][1]._run_batch1_branch(self.contexts[index], branch, weight, None)

    def _encoder_segment(self, index, branch):
        value = self._branch(index, branch)
        value = self.processors[index](value, self.condition, text=self.encoder_text)[0]
        self.contexts[index + 1].copy_(value)
        if index + 1 < len(self.specs):
            logits = self.specs[index + 1][1].router(self.condition, self.contexts[index + 1])
            self.logits[index + 1].copy_(logits)
            self.route_ids[index + 1].copy_(logits.argmax(-1))

    @staticmethod
    def _decode(model, route, inputs):
        from model_hierarchy_hybrid import RMSNorm, layer_norm_fn, map_to_tokens, rms_norm_fn, tokens_to_map
        bottleneck = inputs["bottleneck_map"]
        condition, text, skips = inputs["condition"], inputs["decoder_text"], inputs["skip_maps"]
        value = model.bottleneck_proj(bottleneck)
        if not isinstance(value, torch.Tensor):
            value = bottleneck
        if route not in model.disabled_stage_resolutions:
            anchor_condition = model.decoder_anchor_condition_proj(condition)
            anchor_text = model.decoder_anchor_text_proj(text)
            value = model.decoder_anchor_pre_mamba_blocks(value)
            value = model.decoder_anchor_processor(value, anchor_condition, text=anchor_text)[0]
            value = model.decoder_anchor_post_mamba_blocks(value)
        for resolution in model.decoder_stage_resolutions:
            value = model._apply_decoder_stage(resolution, value, skips.get(resolution), condition, text)[0]
        tokens = map_to_tokens(value)
        if not model.fused_add_norm:
            tokens = model.norm_f(tokens.to(dtype=model.norm_f.weight.dtype))
        else:
            norm = rms_norm_fn if isinstance(model.norm_f, RMSNorm) else layer_norm_fn
            tokens = norm(tokens, model.norm_f.weight, model.norm_f.bias, eps=model.norm_f.eps,
                          residual=None, prenorm=False, residual_in_fp32=False)
        return model.forward_prediction_head({"final_map": tokens_to_map(tokens, value.shape[1:3]),
            "bottleneck_map": bottleneck, "skip_maps": skips, "condition": condition, "stage_router_weights": {}})

    @torch.inference_mode()
    def __call__(self, x, t, y=None, **kwargs):
        if self.model.training or kwargs:
            raise ValueError("COCO graph inference requires model.eval() and only x, t, y")
        inputs = ((x, self.static_x, "x"), (t, self.static_t, "t"), (y, self.static_y, "y"))
        for value, captured, label in inputs:
            if (value is None or value.shape != captured.shape or value.dtype != captured.dtype
                    or value.device != captured.device):
                raise ValueError(f"{label} must keep its captured shape, dtype and device")
        for value, captured, _ in inputs:
            captured.copy_(value)
        self.prefix_graph.replay()
        branches = []
        for route_id, bank in zip(self.route_ids, self.encoder_graphs):
            branch = int(route_id.item())
            bank[branch].replay()
            branches.append(branch)
        self.decoder_graphs[0].replay()
        self.last_encoder_routes, self.last_decoder_route = tuple(branches), self.routes[0]
        return self.output.clone()
