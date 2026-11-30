"""Route-specific CUDA graphs for batch-1 MoH encoder depth experts."""

from __future__ import annotations

import contextlib

import torch


def _autocast_context(amp):
    if amp == "none":
        return contextlib.nullcontext()
    dtype = torch.float16 if amp == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


class EncoderDepthBatch1CudaGraphs:
    """Capture one graph for each shallow/base/deep EDR execution path."""

    def __init__(self, processor, context_map, condition, text, amp="fp16"):
        if int(context_map.shape[0]) != 1:
            raise ValueError("Encoder depth CUDA graphs require batch size 1")
        self.processor = processor
        self.amp = amp
        self.graphs = {}
        self.outputs = {}
        self.static_context = {}
        self.static_condition = {}
        self.static_text = {}
        for branch_idx in range(len(processor.branch_depths)):
            self.static_context[branch_idx] = context_map.detach().clone()
            self.static_condition[branch_idx] = condition.detach().clone()
            self.static_text[branch_idx] = (
                None if text is None else text.detach().clone()
            )

    def capture(self):
        device = next(self.processor.parameters()).device
        for branch_idx, depth in enumerate(self.processor.branch_depths):
            context_map = self.static_context[branch_idx]
            condition = self.static_condition[branch_idx]
            text = self.static_text[branch_idx]
            for _ in range(3):
                with _autocast_context(self.amp):
                    self.outputs[branch_idx] = self.processor._run_depth(
                        context_map,
                        condition,
                        text,
                        depth,
                    )[0]
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                with _autocast_context(self.amp):
                    self.outputs[branch_idx] = self.processor._run_depth(
                        context_map,
                        condition,
                        text,
                        depth,
                    )[0]
            self.graphs[branch_idx] = graph
        torch.cuda.synchronize(device)

    def replay(self, branch_idx, context_map, condition, text=None):
        branch_idx = int(branch_idx)
        self.static_context[branch_idx].copy_(context_map)
        self.static_condition[branch_idx].copy_(condition)
        if text is not None:
            static_text = self.static_text[branch_idx]
            if static_text is None:
                raise RuntimeError("Captured EDR graph does not accept text input")
            static_text.copy_(text)
        self.graphs[branch_idx].replay()
        return self.outputs[branch_idx]


@torch.inference_mode()
def install_encoder_depth_batch1_cuda_graphs(
    model,
    example_x,
    example_t,
    example_y=None,
    *,
    amp="fp16",
):
    """Collect stage inputs once and attach route graphs to every EDR processor."""
    processors = [
        module
        for module in model.modules()
        if module.__class__.__name__ == "RoutedEncoderMambaDepthProcessor"
    ]
    if not processors:
        return []

    examples = {}
    handles = []

    def capture_inputs(module, args, kwargs):
        if module in examples:
            return
        context_map = args[0]
        condition = args[1]
        text = kwargs.get("text")
        examples[module] = (
            context_map.detach().clone(),
            condition.detach().clone(),
            None if text is None else text.detach().clone(),
        )

    for processor in processors:
        handles.append(
            processor.register_forward_pre_hook(capture_inputs, with_kwargs=True)
        )
    try:
        with _autocast_context(amp):
            model.forward_transport(example_x, example_t, y=example_y)
    finally:
        for handle in handles:
            handle.remove()

    missing = [processor for processor in processors if processor not in examples]
    if missing:
        raise RuntimeError(
            f"Failed to collect inputs for {len(missing)} encoder depth processors"
        )

    installed = []
    for processor in processors:
        context_map, condition, text = examples[processor]
        runner = EncoderDepthBatch1CudaGraphs(
            processor,
            context_map,
            condition,
            text,
            amp=amp,
        )
        runner.capture()
        processor._moh_encoder_depth_cuda_graphs = runner
        processor.use_encoder_depth_cuda_graph = True
        installed.append(
            {
                "resolution": int(processor.resolution),
                "depths": [int(depth) for depth in processor.branch_depths],
            }
        )
    return installed
