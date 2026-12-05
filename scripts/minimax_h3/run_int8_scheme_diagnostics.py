"""Diagnostic MiniMax-H3 entry: per-linear error of several INT8 schemes on the real activations of a bf16 run.

Runs `run_dynamic_modular_vmm.py` unchanged (use the bf16 recipe, not `--int8-transformer`) and observes the six
linears of every transformer block. The outputs stay the exact bf16 ones, so the video must be bitwise identical to
the same run without this entry. On the sampled forwards, two row chunks of each linear's real input are also pushed
through every scheme of `int8_simulation.COMPARISON_SCHEMES` (all rotated by the group-256 regular Hadamard matrix):

  w8a8_row_channel     INT8 activations per row, INT8 weights per output channel (the current INT8 path)
  w8a16_uint8_g1024    bf16 activations, uint8 asymmetric weights per 1024-column group (the SDNQ weight-only setup)
  w8a8_row_wg1024      INT8 activations per row, INT8 weights per 1024-column group
  w8a8_ag128_channel   INT8 activations per 128-column group, INT8 weights per output channel
  w8a8_ag128_wg128     INT8 activations and weights per 128-column group

and the relative L2 error against the exact float32 product is stored per linear, forward and scheme in
`metrics.json` (the runner keeps observer reports under `block_influence`; schema `int8_scheme_comparison_v1`).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.helpers.pytorch_allocator import configure_pytorch_allocator

configure_pytorch_allocator()


class SchemeComparisonObserver:
    def __init__(self, forwards, targets_fn):
        self.forwards = forwards
        self.targets_fn = targets_fn
        self.mode = None
        self.handle = None

    def attach(self, transformer):
        from int8_simulation import SchemeComparisonMode

        # 1,024-row samples keep the float32 scheme copies of a 14,336-wide input near 0.4 GB.
        self.mode = SchemeComparisonMode(self.targets_fn(transformer), forwards=self.forwards, chunk_rows=1024)
        self.handle = transformer.register_forward_pre_hook(lambda module, args: self.mode.begin_forward())
        self.mode.__enter__()  # only the listed weights are observed; every result is the original one

    def report(self):
        self.mode.finish()
        return self.mode.report()

    def detach(self):
        if self.mode is not None:
            self.mode.__exit__(None, None, None)
            self.handle.remove()
            self.mode = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--scheme-forwards", default="0,4,9,14,18",
                        help="Zero-based forwards whose linears are compared (default 0,4,9,14,18).")
    probe_args, runner_args = parser.parse_known_args()
    if "--int8-transformer" in runner_args or "--int8-simulation" in runner_args:
        parser.error("Run this diagnostic on the bf16 recipe: it compares schemes against the exact products.")
    forwards = [int(value) for value in probe_args.scheme_forwards.split(",") if value.strip()]
    # Importing the runner runs its allocator bootstrap before any CUDA-owning import.
    from scripts.minimax_h3 import run_dynamic_modular_vmm as runner

    observer = SchemeComparisonObserver(forwards, runner.int8_simulation_targets)
    runner.main(runner_args, transformer_observer=observer)
