"""BF16 batch-1 inference with native arithmetic and segmented CUDA graphs.

Every dynamic router still selects its branch from the current input. Graphs
cover the operations between routers, including normalization and controller
summaries. No numerical approximation or fixed routing plan is used.
"""

from __future__ import annotations

import math

import torch


class BF16Batch1Inference:
    """Capture an eval-mode integrated-controller MoH for repeated inference.

    Supports the unconditional, shared-prefix EDR / routed CMR hierarchy used
    by the adaptive CelebA checkpoint. Inputs must keep their capture shapes,
    dtypes and CUDA device. Weights and model settings must stay fixed after
    capture. A runner owns mutable graph buffers: use it on one stream at a
    time. Returned predictions own their storage and are safe for ODE solvers.

    PyTorch's native FP32 GroupNorm/GELU under BF16 autocast is preserved.
    Capture is a one-time cost; it is not part of steady-state latency.
    """

    @torch.inference_mode()
    def __init__(self, model, example_x, example_t):
        if model.training:
            raise ValueError("BF16Batch1Inference requires model.eval()")
        if not example_x.is_cuda or example_x.shape[0] != 1:
            raise ValueError("BF16Batch1Inference requires CUDA batch size 1")
        if example_t.shape != (1,) or example_t.device != example_x.device:
            raise ValueError("example_t must have shape [1] on the input CUDA device")
        if model.has_text or getattr(model, "num_classes", -1) > 0:
            raise ValueError("This runner currently supports unconditional checkpoints")
        if model.integrated_router_controller is None:
            raise ValueError("An integrated router controller is required")
        if getattr(model, "use_upfront_encoder_routing_plan", False):
            raise ValueError("Upfront encoder routing plans are not supported")
        controller = model.integrated_router_controller
        if controller.stage_select_threshold_mode != "fixed" or controller.stage_select_warmup_steps > 0:
            raise ValueError("This runner requires fixed thresholds without selection warmup")

        # Deferred imports avoid the backbone -> moh_cuda import cycle.
        from model_hierarchy_hybrid import tokens_to_map
        from .dynamic_decoder import run_static_dynamic_decoder_route

        self.model = model
        self.device = example_x.device
        self._tokens_to_map = tokens_to_map
        self._decode = run_static_dynamic_decoder_route
        self.static_x = example_x.detach().clone()
        self.static_t = example_t.detach().clone()
        # Match TimestepEmbedder's CPU-computed constants exactly. Moving a
        # freshly created CPU frequency tensor to CUDA during capture is illegal.
        embedder = model.t_embedder
        if embedder.__class__.__name__ != "TimestepEmbedder":
            raise ValueError("Unsupported timestep embedder")
        half = embedder.frequency_embedding_size // 2
        self.timestep_frequencies = torch.exp(
            -math.log(10000) * torch.arange(0, half, dtype=embedder.dtype) / half
        ).to(self.device)
        self.routes = tuple(int(r) for r in model.dynamic_bottleneck_candidates_ascending)
        self.last_encoder_routes = ()
        self.last_decoder_route = None
        self.specs = [("edr", model.highres_processor, model.patch_side_len,
                       model.highres_stage_depth)]
        for layout, downsampler in zip(model.hierarchy_stage_layout, model.downsamplers):
            resolution = int(layout["output_resolution"][0])
            self.specs.append(("cmr", downsampler, resolution, model.hierarchy_stage_depth))
            if resolution > model.fusion_anchor_resolution:
                processor = model.encoder_processors[str(resolution)]
                depth = model.hierarchy_stage_depth
            else:
                processor = model.bottleneck_processor
                depth = model.bottleneck_stage_depth
            self.specs.append(("edr", processor, resolution, depth))
        for kind, processor, _, _ in self.specs:
            expected = "RoutedEncoderMambaDepthProcessor" if kind == "edr" else "RoutedCompressionDownsample2d"
            if processor.__class__.__name__ != expected:
                raise ValueError(f"Unsupported {kind} processor: {processor.__class__.__name__}")
            if kind == "edr" and processor.use_prefix_efficient_depth_router:
                raise ValueError("Prefix-efficient EDR is not supported by this runner")
        for module in model.modules():
            if hasattr(module, "collect_runtime_stats"):
                module.collect_runtime_stats = False
            if hasattr(module, "use_fused_groupnorm_gelu"):
                module.use_fused_groupnorm_gelu = False

        with torch.cuda.device(self.device):
            self.prefix_graph, front = self._capture(self._front)
            context, self.condition, self.encoder_text, self.decoder_text, self.prior, logits, route_id = front
            self.contexts = [context]
            self.logits = [logits]
            self.route_ids = [route_id]
            self.channel_gates = [None]
            self.skip_maps = {}
            self.encoder_graphs = []
            # Branches run sequentially and copy their outputs into persistent
            # buffers outside this pool. Their temporary storage can be shared.
            # Prefix outputs stay alive in a separate pool throughout a call.
            self.scratch_pool = torch.cuda.graph_pool_handle()
            self.decoder_route_id = torch.empty((1,), dtype=torch.long, device=self.device)
            self.stage_weights = {}

            for index, (kind, processor, resolution, _) in enumerate(self.specs):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    example = self._branch(index, 1)
                output = example.detach().clone()
                self.contexts.append(output)
                if kind == "edr" and (
                    resolution in model.required_skip_resolutions
                    or resolution in (model.patch_side_len, model.fusion_anchor_resolution)
                ):
                    self.skip_maps[resolution] = output
                if index + 1 < len(self.specs):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        next_router = self._router(index + 1, output)
                    self.logits.append(next_router["logits"].detach().clone())
                    self.route_ids.append(next_router["logits"].argmax(-1))
                    gate = next_router.get("channel_gate")
                    self.channel_gates.append(None if gate is None else gate.detach().clone())
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        weights, _ = model.integrated_router_controller.compute_stage_weights(
                            self.condition, self.skip_maps, self.prior
                        )
                    self.stage_weights = {r: w.detach().clone() for r, w in weights.items()}
                branches = processor.branch_depths if kind == "edr" else processor.premix_branches
                bank = []
                for branch_idx in range(len(branches)):
                    graph, _ = self._capture(
                        lambda i=index, b=branch_idx: self._encoder_segment(i, b),
                        pool=self.scratch_pool,
                    )
                    bank.append(graph)
                self.encoder_graphs.append(bank)

            self.decoder_inputs = {
                "bottleneck_map": self.contexts[-1],
                "condition": self.condition,
                "decoder_text": self.decoder_text,
                "skip_maps": self.skip_maps,
                "stage_router_weights": self.stage_weights,
            }
            self.decoder_graphs = []
            self.output = None
            for route in self.routes:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    example = self._decode(model, route, self.decoder_inputs)
                if self.output is None:
                    self.output = torch.empty_like(example)
                graph, _ = self._capture(
                    lambda r=route: self._decoder_segment(r), pool=self.scratch_pool
                )
                self.decoder_graphs.append(graph)
            torch.cuda.synchronize(self.device)

    def _capture(self, function, *, pool=None):
        # Run all lazy initialization and cuDNN algorithm selection before capture.
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = function()
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = function()
        return graph, output

    def _front(self):
        model = self.model
        tokens = model.x_embedder(self.static_x)
        # This is the unconditional _get_condition / timestep_embedding path,
        # using the identical cached frequency values prepared above.
        timestep = (self.static_t * 1000.0).to(tokens)
        args = timestep[:, None].float() * self.timestep_frequencies[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if model.t_embedder.frequency_embedding_size % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        condition = model.t_embedder.mlp(embedding.to(dtype=model.t_embedder.dtype))
        text = raw_text = None
        prior = model.integrated_router_controller.compute_scale_prior(condition)
        if model.pos_embed is not None:
            tokens = tokens + model.pos_embed
        context = model.highres_local_stem(self._tokens_to_map(tokens, model.hierarchy_input_size))
        router = model.integrated_router_controller.compute_encoder_depth(
            condition, context, model.patch_side_len, model.highres_stage_depth, prior
        )
        logits = router["logits"]
        return context, condition, text, raw_text if model.has_text else text, prior, logits, logits.argmax(-1)

    def _router(self, index, context):
        kind, _, resolution, depth = self.specs[index]
        controller = self.model.integrated_router_controller
        if kind == "cmr":
            return controller.compute_compression(self.condition, context, resolution, depth, self.prior)
        return controller.compute_encoder_depth(self.condition, context, resolution, depth, self.prior)

    def _branch(self, index, branch_idx):
        kind, processor, _, _ = self.specs[index]
        context = self.contexts[index]
        probabilities = torch.softmax(self.logits[index], dim=-1)
        probability = probabilities[:, branch_idx]
        weight = (1.0 + probability) - probability.detach()
        if kind == "cmr":
            return processor._run_batch1_branch(context, branch_idx, weight, self.channel_gates[index])
        output = processor._run_depth(
            context, self.condition, self.encoder_text, processor.branch_depths[branch_idx]
        )[0]
        return (output * weight.to(output.dtype).view(-1, 1, 1, 1)).to(context.dtype)

    def _encoder_segment(self, index, branch_idx):
        output = self.contexts[index + 1]
        output.copy_(self._branch(index, branch_idx))
        if index + 1 < len(self.specs):
            router = self._router(index + 1, output)
            self.logits[index + 1].copy_(router["logits"])
            self.route_ids[index + 1].copy_(router["logits"].argmax(-1))
            gate = self.channel_gates[index + 1]
            if gate is not None:
                gate.copy_(router["channel_gate"])
        else:
            weights, _ = self.model.integrated_router_controller.compute_stage_weights(
                self.condition, self.skip_maps, self.prior
            )
            for resolution, value in weights.items():
                self.stage_weights[resolution].copy_(value)
            # The original selector takes the first positive stage, falling
            # back to the smallest resolution if no stage is selected.
            selected = torch.stack([
                weights[r].reshape(1, -1).amax(1) > 0
                if r in weights else torch.zeros(1, dtype=torch.bool, device=self.device)
                for r in self.routes
            ], dim=1)
            self.decoder_route_id.copy_(selected.to(torch.int64).argmax(1))

    def _decoder_segment(self, route):
        self.output.copy_(self._decode(self.model, route, self.decoder_inputs))

    @torch.inference_mode()
    def __call__(self, x, t, y=None, **kwargs):
        if self.model.training:
            raise ValueError("Captured inference requires model.eval()")
        if y is not None or kwargs:
            raise ValueError("BF16Batch1Inference only accepts unconditional x, t inputs")
        for value, captured, label in ((x, self.static_x, "x"), (t, self.static_t, "t")):
            if value.shape != captured.shape or value.dtype != captured.dtype or value.device != captured.device:
                raise ValueError(f"{label} must keep its captured shape, dtype and device")
        self.static_x.copy_(x)
        self.static_t.copy_(t)
        self.prefix_graph.replay()
        branches = []
        for route_id, bank in zip(self.route_ids, self.encoder_graphs):
            branch = int(route_id.item())
            bank[branch].replay()
            branches.append(branch)
        decoder_idx = int(self.decoder_route_id.item())
        self.decoder_graphs[decoder_idx].replay()
        self.last_encoder_routes = tuple(branches)
        self.last_decoder_route = self.routes[decoder_idx]
        return self.output.clone()
