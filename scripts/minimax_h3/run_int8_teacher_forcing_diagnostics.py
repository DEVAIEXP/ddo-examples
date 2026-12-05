"""Diagnostic MiniMax-H3 entry: teacher-forced error of INT8 schemes on the whole transformer output.

Runs `run_dynamic_modular_vmm.py` unchanged on the bf16 recipe (not `--int8-transformer`), so the sampled trajectory
and the video stay the bf16 ones. On the selected forwards the transformer is called again on exactly the same
inputs once per scheme, with the six linears of every block simulated by `int8_simulation.simulated_grouped_linear`
(group-256 regular Hadamard rotation, as the real kernels):

  int8_row    INT8 activations per row, INT8 weights per output channel (the comfy-kitchen kernel's scheme)
  int8_g128   INT8 activations and weights per 128 input columns (the own Triton kernel's scheme)

and the relative L2 error of each output tensor (video and audio noise predictions) against the bf16 output is
recorded per forward. Every scheme is measured at the same point of the same trajectory, so the comparison is not
affected by trajectory divergence. The runner keeps observer reports under `block_influence` (schema
`int8_teacher_forcing_v1`).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.helpers.pytorch_allocator import configure_pytorch_allocator

configure_pytorch_allocator()

SCHEMES = {"int8_row": 0, "int8_g128": 128}


class TeacherForcingObserver:
    def __init__(self, forwards, targets_fn):
        self.forwards = set(forwards)
        self.targets_fn = targets_fn
        self.forward_index = -1
        self.inside = False
        self.results = {}
        self.handle = None

    def attach(self, transformer):
        import torch
        import torch.nn.functional as F
        from torch.overrides import TorchFunctionMode

        from int8_simulation import simulated_grouped_linear

        targets = {id(parameter) for parameter in self.targets_fn(transformer).values()}

        class SchemeMode(TorchFunctionMode):
            def __init__(self, group_size):
                super().__init__()
                self.group_size = group_size
                self.calls = 0

            def __torch_function__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if func is F.linear:
                    weight = args[1] if len(args) > 1 else kwargs.get("weight")
                    if id(weight) in targets:
                        self.calls += 1
                        x = args[0] if args else kwargs["input"]
                        bias = args[2] if len(args) > 2 else kwargs.get("bias")
                        return simulated_grouped_linear(x, weight, bias, self.group_size)
                return func(*args, **kwargs)

        def tensors(output):
            items = output if isinstance(output, (tuple, list)) else getattr(output, "to_tuple", lambda: (output,))()
            return [item for item in items if isinstance(item, torch.Tensor)]

        def relative(a, b):
            a, b = a.float(), b.float()
            return ((a - b).norm() / b.norm()).item()

        def hook(module, args, kwargs, output):
            if self.inside:
                return None
            self.forward_index += 1
            if self.forward_index not in self.forwards:
                return None
            reference = [item.detach().clone() for item in tensors(output)]
            entry = {}
            self.inside = True
            try:
                for name, group_size in SCHEMES.items():
                    mode = SchemeMode(group_size)
                    with torch.no_grad(), mode:
                        simulated = tensors(module(*args, **kwargs))
                    if mode.calls < len(targets):
                        raise RuntimeError(f"{name}: only {mode.calls} of {len(targets)} linears simulated")
                    entry[name] = {"relative_error": [relative(s, r) for s, r in zip(simulated, reference)],
                                   "linear_calls": mode.calls}
                    del simulated
            finally:
                self.inside = False
            self.results[self.forward_index] = entry
            return None  # the bf16 output continues the trajectory unchanged

        self.handle = transformer.register_forward_hook(hook, with_kwargs=True)

    def report(self):
        return {"schema": "int8_teacher_forcing_v1", "schemes": SCHEMES, "rotation": "regular_hadamard_256",
                "outputs": "relative L2 of each transformer output tensor (video, audio noise prediction) vs bf16",
                "forwards": {str(key): value for key, value in sorted(self.results.items())}}

    def detach(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--teacher-forcing-forwards", default="0,4,9,14,18",
                        help="Zero-based forwards re-run with each INT8 scheme (default 0,4,9,14,18).")
    probe_args, runner_args = parser.parse_known_args()
    if "--int8-transformer" in runner_args or "--int8-simulation" in runner_args:
        parser.error("Run this diagnostic on the bf16 recipe: the schemes are compared against its outputs.")
    forwards = [int(value) for value in probe_args.teacher_forcing_forwards.split(",") if value.strip()]
    # Importing the runner runs its allocator bootstrap before any CUDA-owning import.
    from scripts.minimax_h3 import run_dynamic_modular_vmm as runner

    runner.main(runner_args, transformer_observer=TeacherForcingObserver(forwards, runner.int8_simulation_targets))
