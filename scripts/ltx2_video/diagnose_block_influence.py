"""Diagnostic LTX-2.3 video entry: per-block influence of the transformer on the native VMM runner.

Runs `run_dynamic_modular_vmm_distilled.py` unchanged, with every argument passed through, and attaches a read-only
probe (`scripts/helpers/ltx2/block_influence.py`) to the transformer for the denoise. For every forward and block it
records how much the block changes the video and audio streams (relative update and row cosine) and how much its
update changes from the previous step. The report is stored in `metrics.json` under `block_influence`, with the
eight lowest-update and lowest-step-change blocks per stream.

The probe only reads tensors, so the video must stay bitwise identical to the same run without it. It refuses
`--inplace-residuals` (the block would overwrite the input it compares). Repeat over several prompts and inputs with
distinct `--output-dir`s before drawing any pruning or caching conclusion: one prompt is not a calibration set.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def split_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--probe-video-sample-rows", type=int, default=512,
                        help="Seeded video rows kept per block for the step-to-step comparison.")
    parser.add_argument("--probe-seed", type=int, default=0)
    probe_args, runner_args = parser.parse_known_args(argv)
    if probe_args.probe_video_sample_rows < 1:
        parser.error("--probe-video-sample-rows must be positive")
    for refused in ("--inplace-residuals", "--build-ddo-profile"):
        if refused in runner_args:
            parser.error(f"{refused} is not supported by the block-influence probe.")
    return probe_args, runner_args


if __name__ == "__main__":
    probe_args, runner_args = split_arguments()
    from scripts.ltx2_video.run_dynamic_modular_vmm_distilled import main as run_native_vmm
    from scripts.helpers.ltx2.block_influence import LTXBlockInfluenceProbe

    probe = LTXBlockInfluenceProbe(video_sample_rows=probe_args.probe_video_sample_rows, seed=probe_args.probe_seed)
    run_native_vmm(runner_args, transformer_observer=probe)
