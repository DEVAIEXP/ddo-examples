"""Diagnostic MiniMax-H3 entry: per-block influence of the transformer on the native VMM runner.

Runs `run_dynamic_modular_vmm.py` unchanged, with every argument passed through, and attaches a read-only probe
(`scripts/helpers/minimax_h3_block_influence.py`) to the transformer for the denoise. For every forward and
block it records how much the block changes the video, audio and text rows (relative update and row cosine)
and how much its update changes from the previous step. The report is stored in `metrics.json` under
`block_influence`, with the eight lowest-update blocks compared with the blocks H3-Tiny removed.

The probe only reads tensors, so the video must stay bitwise identical to the same run without it; measuring
costs a few reductions per block and about 0.7 GiB of device memory for the stored step sample. Use the model
optimizations of attribution row 4 (`--text-encoder-read-layers-only --adaln-free-transformer` and the saved
`--adaln-table`) for the shortest run, and repeat over several prompts with distinct `--output-dir`s before
drawing any pruning or caching conclusion: one prompt is not a calibration set.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.helpers.pytorch_allocator import configure_pytorch_allocator

configure_pytorch_allocator()


def split_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--probe-video-sample-rows", type=int, default=512,
                        help="Seeded video rows kept per block for the step-to-step comparison.")
    parser.add_argument("--probe-seed", type=int, default=0)
    probe_args, runner_args = parser.parse_known_args(argv)
    if probe_args.probe_video_sample_rows < 1:
        parser.error("--probe-video-sample-rows must be positive")
    if "--build-ddo-profile" in runner_args:
        parser.error("Profile builds are not diagnostics; build the profile with run_dynamic_modular_vmm.py first.")
    return probe_args, runner_args


if __name__ == "__main__":
    probe_args, runner_args = split_arguments()
    # Importing the runner runs its allocator bootstrap before any CUDA-owning import.
    from scripts.minimax_h3 import run_dynamic_modular_vmm as runner
    from scripts.helpers.minimax_h3_block_influence import BlockInfluenceProbe

    probe = BlockInfluenceProbe(video_sample_rows=probe_args.probe_video_sample_rows, seed=probe_args.probe_seed)
    runner.main(runner_args, transformer_observer=probe)
