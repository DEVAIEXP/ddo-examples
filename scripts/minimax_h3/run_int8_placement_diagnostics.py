"""Diagnostic MiniMax-H3 entry: where the INT8 linear weights are when they run, and how long they take.

Runs `run_dynamic_modular_vmm.py` unchanged (pass `--int8-transformer ...` and the usual arguments) and attaches a
read-only observer to the transformer. For a few blocks it records, at each INT8 linear call of the first forwards,
the device, dtype, contiguity and data pointer of the weight and its scale, and the GPU time of the call and of the
whole block (CUDA events around a device synchronization, so timings are diagnostic, not benchmark values). The
runner stores every observer report in `metrics.json` under `block_influence`; this one has the schema
`int8_placement_report_v1`. The output is not changed.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.helpers.pytorch_allocator import configure_pytorch_allocator

configure_pytorch_allocator()


class Int8PlacementObserver:
    def __init__(self, blocks=(0, 1, 25, 49), forwards=2):
        self.blocks = blocks
        self.forwards = forwards
        self.records = []
        self.handles = []
        self.forward_index = -1

    def attach(self, transformer):
        import torch

        from kernels.int8_quant import Int8Linear

        def begin(module, args):
            self.forward_index += 1

        self.handles.append(transformer.register_forward_pre_hook(begin))
        for index in self.blocks:
            block = transformer.transformer_blocks[index]
            for name, module in block.named_modules():
                if isinstance(module, Int8Linear):
                    self._watch(module, f"transformer_blocks.{index}.{name}", torch)
            self._watch(block, f"transformer_blocks.{index}", torch, describe=False)

    def _watch(self, module, label, torch, describe=True):
        state = {}

        def pre(mod, args):
            if self.forward_index >= self.forwards:
                return
            torch.cuda.synchronize()
            entry = {"forward": self.forward_index, "module": label}
            if describe:
                for attribute in ("weight", "weight_scale"):
                    tensor = getattr(mod, attribute)
                    entry[attribute] = {"device": str(tensor.device), "dtype": str(tensor.dtype),
                                        "contiguous": tensor.is_contiguous(), "shape": list(tensor.shape),
                                        "data_ptr": tensor.data_ptr(), "pinned": tensor.device.type == "cpu"
                                        and tensor.is_pinned()}
                entry["input"] = {"device": str(args[0].device), "dtype": str(args[0].dtype),
                                  "shape": list(args[0].shape), "contiguous": args[0].is_contiguous()}
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            state["start"], state["entry"] = start, entry

        def post(mod, args, output):
            if "entry" not in state:
                return
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            end.synchronize()
            entry = state.pop("entry")
            entry["gpu_ms"] = state.pop("start").elapsed_time(end)
            self.records.append(entry)

        self.handles.append(module.register_forward_pre_hook(pre))
        self.handles.append(module.register_forward_hook(post))

    def report(self):
        return {"schema": "int8_placement_report_v1", "records": self.records}

    def detach(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    _, runner_args = parser.parse_known_args()
    if "--int8-transformer" not in runner_args:
        parser.error("Pass --int8-transformer ROOT (this diagnostic observes INT8 linears).")
    # Importing the runner runs its allocator bootstrap before any CUDA-owning import.
    from scripts.minimax_h3 import run_dynamic_modular_vmm as runner

    observer = Int8PlacementObserver()
    runner.main(runner_args, transformer_observer=observer)
