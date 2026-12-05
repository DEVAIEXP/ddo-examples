"""MiniMax-H3 saved SDNQ runner arguments (CPU only; no CUDA, weights or SDNQ import)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.minimax_h3 import run_dynamic_modular_sdnq as runner  # noqa: E402

EXACT = ["--text-encoder-read-layers-only", "--adaln-free-transformer", "--adaln-table", "table.safetensors",
         "--vae-resident-decoder", "--vae-offload-decoded-chunks", "--vae-denormalize-frames", "8",
         "--rotary-without-concat", "--feed-forward-chunk-size", "4096", "--normalization-chunk-size", "4096"]


def test_defaults_select_the_pinned_checkpoint_on_sdnq_runtime_without_purge():
    args = runner.parse_args([])
    assert args.ddo_preset == "one_shot_fast" and args.model_path == runner.MODEL_PATH
    assert (args.sdnq_model_path, args.sdnq_revision) == (runner.SDNQ_MODEL, runner.SDNQ_REVISION)
    assert (args.width, args.height, args.num_frames, args.steps) == (864, 480, 124, 20)
    assert all(getattr(args, "purge_" + phase) is False for phase in ("before_run", "before_transformer", "after_run"))
    assert args.block_cache_policy is None and args.transformer_attention == "default"


def test_settings_select_packed_runtime_or_the_leaf_control():
    import torch

    assert not torch.cuda.is_initialized()
    sdnq = runner.sdnq_settings(runner.parse_args([]), "cuda:0")
    leaf = runner.sdnq_settings(runner.parse_args(["--ddo-preset", runner.LEAF_PRESET]), "cuda:0")
    assert (sdnq.execution_mode, sdnq.plan) == ("sdnq_runtime", False)
    assert (leaf.execution_mode, leaf.plan) == ("plan", True)
    assert not torch.cuda.is_initialized()


def test_exact_and_fast_options_match_the_vmm_runner_vocabulary():
    args = runner.parse_args(EXACT + ["--width", "1280", "--height", "704", "--transformer-attention", "flash-attn2",
                                      "--block-cache-spans", "3-16", "--block-cache-reuse-forwards", "7-14",
                                      "--block-cache-delta-dtype", "same"])
    assert args.adaln_free_transformer and args.feed_forward_chunk_size == 4096
    assert args.block_cache_policy["delta_dtype"] == "same"


def test_local_checkpoint_keeps_no_hub_revision(tmp_path):
    args = runner.parse_args(["--sdnq-model-path", str(tmp_path)])
    assert args.sdnq_revision is None


@pytest.mark.parametrize("argv", [
    ["--adaln-table", "t.safetensors"],
    ["--ddo-preset", runner.LEAF_PRESET, "--ddo-profile", "p"],
    ["--validate-ddo-profile"],
    ["--build-ddo-profile"],
    ["--block-cache-spans", "3-16"],
    ["--ddo-profile", "p", "--build-ddo-profile", "--block-cache-spans", "3-16", "--block-cache-reuse-forwards", "7"],
    ["--vae-resident-decoder", "--vae-stream"],
    ["--width", "1000"],
    ["--ddo-preset", "auto"],
])
def test_invalid_combinations_are_rejected(argv):
    with pytest.raises(SystemExit):
        runner.parse_args(argv)


def test_sdnq_runner_has_no_native_vmm_bootstrap():
    source = (ROOT / "scripts/minimax_h3/run_dynamic_modular_sdnq.py").read_text(encoding="utf-8")
    assert "ensure_vmm_fast_process" not in source and "from_pretrained_with_dynamic_offload" not in source
