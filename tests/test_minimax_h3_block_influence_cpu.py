"""The MiniMax-H3 block influence probe only reads tensors and reports per-block statistics (CPU only)."""

import importlib
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "modular_diffusers" / "custom_blocks" / "minimax_h3"
sys.path.insert(0, str(ROOT))

pytestmark = pytest.mark.skipif(not (BLOCKS / "modular_config.json").is_file(),
                                reason="the ignored minimax_h3 custom-block clone is not present")


@pytest.fixture
def transformer_module(monkeypatch):
    import torch
    from diffusers import ModularPipelineBlocks

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("CPU tests must not initialize CUDA"))
    ModularPipelineBlocks.from_pretrained(str(BLOCKS), trust_remote_code=True)
    return importlib.import_module("diffusers_modules.local.transformer_minimax_h3")


def test_probe_leaves_outputs_bitwise_unchanged_and_reports_every_block(transformer_module):
    import torch

    from scripts.helpers.minimax_h3_block_influence import BlockInfluenceProbe
    from tests.test_minimax_h3_adaln_free_load_cpu import packed_inputs, tiny_original

    model = tiny_original(transformer_module)
    timesteps = [torch.tensor([0.25, 0.75]), torch.tensor([0.2, 0.75])]
    with torch.no_grad():
        expected = [model(**packed_inputs(t)) for t in timesteps]
    probe = BlockInfluenceProbe(video_sample_rows=2).attach(model)
    with torch.no_grad():
        observed = [model(**packed_inputs(t)) for t in timesteps]
    report = probe.report()
    probe.detach()
    assert all(torch.equal(a, b) for pair in zip(expected, observed) for a, b in zip(*pair))
    assert len(report["forwards"]) == 2 and report["schema"] == "minimax_h3_block_influence_v1"
    for name in ("video", "audio", "text"):
        first, second = report["forwards"][0][name], report["forwards"][1][name]
        assert len(first["relative_update"]) == len(model.transformer_blocks) == 3
        assert all(value > 0 and math.isfinite(value) for value in first["relative_update"])
        assert all(-1.0 <= value <= 1.0 + 1e-6 for value in first["token_cosine"])
        assert first["step_relative_change"] == [None, None, None]
        assert all(value is not None and value >= 0 for value in second["step_relative_change"])
        assert len(report["summary"][name]["lowest_update_blocks"]) == 3
    # Detached: further forwards add nothing.
    with torch.no_grad():
        model(**packed_inputs(timesteps[0]))
    assert len(probe.forwards) == 2


def test_diagnostic_entry_passes_runner_arguments_through_and_refuses_profile_builds():
    sys.path.insert(0, str(ROOT))
    from scripts.minimax_h3.run_block_influence_diagnostics import split_arguments

    probe_args, runner_args = split_arguments(["--probe-video-sample-rows", "64", "--steps", "4",
                                               "--adaln-free-transformer"])
    assert probe_args.probe_video_sample_rows == 64 and runner_args == ["--steps", "4", "--adaln-free-transformer"]
    with pytest.raises(SystemExit):
        split_arguments(["--build-ddo-profile"])
