"""The MiniMax-H3 Leaf runner stages the t2va workflow with the recipe defaults (CPU only)."""

import ast
import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/minimax_h3/run_diffusers_leaf.py"


@pytest.fixture
def runner(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("CPU tests must not initialize CUDA"))
    monkeypatch.setattr(sys, "argv", [str(RUNNER)])
    sys.modules.pop("scripts.minimax_h3.run_diffusers_leaf", None)
    return importlib.import_module("scripts.minimax_h3.run_diffusers_leaf")


def phase_names():
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "phase"
             and node.args and isinstance(node.args[0], ast.Constant)]
    return [node.args[0].value for node in sorted(calls, key=lambda node: (node.lineno, node.col_offset))]


def test_defaults_follow_the_diffusers_recipes_base_example(runner):
    args = runner.parse_args([])
    assert (args.model_path, args.width, args.height, args.num_frames, args.steps, args.seed) == (
        "MiniMaxAI/MiniMax-H3", 864, 480, 124, 20, 2236370900)
    assert args.prompt.startswith("integrated_multimodal_description: ")
    assert "overall_soundscape: " in args.prompt and "non_diegetic_music: " in args.prompt
    assert args.record_stream is False and args.no_stream_offload is False
    # Every optimization is opt-in; the default run is the baseline.
    assert not (args.precompute_adaln or args.adaln_free_transformer or args.vae_stream)
    assert args.adaln_table is None and not args.text_encoder_read_layers_only
    assert not (args.vae_offload_decoded_chunks or args.vae_resident_decoder)


def test_a_resident_decoder_rejects_the_vae_leaf_stream(runner):
    with pytest.raises(SystemExit):
        runner.parse_args(["--vae-resident-decoder", "--vae-stream"])


def test_a_saved_adaln_table_implies_precomputation(runner, tmp_path):
    args = runner.parse_args(["--adaln-table", str(tmp_path / "t.safetensors")])
    assert args.precompute_adaln and args.adaln_table == tmp_path / "t.safetensors"


def test_the_adaln_free_class_needs_no_precompute_flag(runner, tmp_path):
    args = runner.parse_args(["--adaln-free-transformer", "--adaln-table", str(tmp_path / "t.safetensors")])
    assert args.adaln_free_transformer and not args.precompute_adaln


def test_each_component_has_its_own_load_attach_run_and_cleanup_phase():
    assert phase_names() == [
        "metadata",
        "load_text_encoder", "attach_text_encoder", "encode", "cleanup_text_encoder",
        "purge_before_transformer",
        "load_transformer", "prepare", "precompute_adaln", "attach_transformer", "denoise", "cleanup_transformer",
        "load_vae", "attach_vae", "decode_video", "cleanup_vae",
        "load_audio_vae", "attach_audio_vae", "decode_audio", "cleanup_audio_vae",
        "save_video",
    ]


def test_canvas_and_stream_controls_are_validated(runner):
    for argv in (["--width", "860"], ["--height", "470"], ["--steps", "0"]):
        with pytest.raises(SystemExit):
            runner.parse_args(argv)
    assert runner.parse_args(["--record-stream", "--no-stream-offload"]).record_stream is False


def test_preparation_defaults_match_the_pipeline_fallbacks():
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline

    from scripts.minimax_h3.run_diffusers_leaf import PREPARATION_DEFAULTS

    empty = MiniMaxH3ModularPipeline.__new__(MiniMaxH3ModularPipeline)
    assert PREPARATION_DEFAULTS == {
        "vae_latent_channels": empty.vae_latent_channels, "vae_clip_length": empty.vae_frames_per_chunk,
        "audio_sampling_rate": empty.audio_sampling_rate, "audio_latent_channels": empty.audio_latent_channels,
        "patch_size": list(empty.patch_size),
    }
