"""MiniMax-H3 native VMM runner arguments (CPU only; no CUDA, weights or native bootstrap)."""

import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


def parse(argv):
    # Import with "--help" in argv: the runner skips its fresh-process bootstrap, so only parsing runs.
    sys.path.insert(0, str(ROOT))
    with mock.patch.object(sys, "argv", ["runner", "--help"]):
        module = __import__("scripts.minimax_h3.run_dynamic_modular_vmm", fromlist=["parse_args"])
    return module.parse_args(argv)


def test_defaults_are_native_vmm_with_the_recipe_workload_and_no_model_optimizations():
    args = parse([])
    assert (args.ddo_backend, args.ddo_preset) == ("vmm", "auto")
    assert args.text_encoder_native_vmm is True and args.text_encoder_vmm_resident_weight_budget_gb == 4.0
    assert (args.width, args.height, args.num_frames, args.steps, args.seed) == (864, 480, 124, 20, 2236370900)
    assert not (args.text_encoder_read_layers_only or args.precompute_adaln or args.adaln_free_transformer)
    assert not (args.vae_stream or args.vae_resident_decoder or args.vae_offload_decoded_chunks)
    assert args.adaln_table is None and args.ddo_profile is None
    assert args.vae_denormalize_frames is None and args.feed_forward_chunk_size == 0


def test_feed_forward_chunking_gets_its_own_profile():
    optimized = ["--ddo-profile", "auto", "--text-encoder-read-layers-only", "--adaln-free-transformer"]
    assert parse(optimized + ["--feed-forward-chunk-size", "0"]).ddo_profile == "minimax-h3-864x480x124-a1f00b14"
    chunked = parse(optimized + ["--feed-forward-chunk-size", "4096"])
    assert chunked.feed_forward_chunk_size == 4096 and chunked.ddo_profile != "minimax-h3-864x480x124-a1f00b14"
    norm = parse(optimized + ["--normalization-chunk-size", "4096"])
    assert norm.normalization_chunk_size == 4096
    assert len({norm.ddo_profile, chunked.ddo_profile, "minimax-h3-864x480x124-a1f00b14"}) == 3
    assert parse(optimized).normalization_chunk_size == 0
    inplace = parse(optimized + ["--inplace-residuals"])
    assert inplace.inplace_residuals and not parse(optimized).inplace_residuals
    assert inplace.ddo_profile not in {norm.ddo_profile, chunked.ddo_profile, "minimax-h3-864x480x124-a1f00b14"}
    rotary = parse(optimized + ["--rotary-without-concat"])
    assert rotary.rotary_without_concat and not parse(optimized).rotary_without_concat
    assert rotary.ddo_profile != "minimax-h3-864x480x124-a1f00b14"


def test_frame_batched_denormalization_is_opt_in_and_leaves_profile_names_alone():
    optimized = ["--ddo-profile", "auto", "--text-encoder-read-layers-only", "--adaln-free-transformer"]
    args = parse(optimized + ["--vae-denormalize-frames", "8"])
    assert args.vae_denormalize_frames == 8
    assert args.ddo_profile == parse(optimized).ddo_profile == "minimax-h3-864x480x124-a1f00b14"


def test_the_leaf_encoder_route_and_the_optimizations_are_opt_in(tmp_path):
    args = parse(["--no-text-encoder-native-vmm", "--text-encoder-read-layers-only", "--adaln-free-transformer",
                  "--adaln-table", str(tmp_path / "t.safetensors"), "--vae-resident-decoder",
                  "--vae-offload-decoded-chunks"])
    assert args.text_encoder_native_vmm is False and args.text_encoder_vmm_resident_weight_budget_gb is None
    assert args.adaln_free_transformer and not args.precompute_adaln
    assert parse(["--adaln-table", str(tmp_path / "t.safetensors")]).precompute_adaln


def test_profile_names_follow_the_workload_and_the_transformer_options():
    plain = parse(["--ddo-profile", "auto"]).ddo_profile
    assert plain.startswith("minimax-h3-864x480x124-")
    assert parse(["--ddo-profile", "auto", "--adaln-free-transformer"]).ddo_profile != plain
    assert parse(["--ddo-profile", "auto", "--text-encoder-read-layers-only"]).ddo_profile == plain


@pytest.mark.parametrize("argv", [
    ["--ddo-preset", "nvme_baseline"],
    ["--vae-resident-decoder", "--vae-stream"],
    ["--build-ddo-profile"],
    ["--width", "860"],
    ["--vae-denormalize-frames", "0"],
    ["--feed-forward-chunk-size", "-1"],
    ["--normalization-chunk-size", "-1"],
])
def test_conflicting_or_unsupported_controls_are_rejected(argv):
    with pytest.raises(SystemExit):
        parse(argv)


def test_a_profile_build_runs_three_forwards_whatever_the_steps():
    """MiniMax-H3 counts grid points; DDO needs three forwards to time the floor against the ceiling."""
    sys.path.insert(0, str(ROOT))
    with mock.patch.object(sys, "argv", ["runner", "--help"]):
        module = __import__("scripts.minimax_h3.run_dynamic_modular_vmm", fromlist=["profile_build_grid_points"])
    from scripts.helpers.vmm_profile import BUILD_STEPS

    assert module.profile_build_grid_points() - 1 == BUILD_STEPS == 3


def test_block_cache_is_opt_in_recorded_as_plain_data_and_keeps_the_profile():
    optimized = ["--ddo-profile", "auto", "--text-encoder-read-layers-only", "--adaln-free-transformer",
                 "--rotary-without-concat"]
    assert parse(optimized).block_cache_policy is None
    args = parse(optimized + ["--block-cache-spans", "7-11,13", "--block-cache-reuse-forwards", "6,8,10-12"])
    assert args.block_cache_policy == {"schema": "block_step_cache_policy_v1", "name": None,
                                       "spans": [[7, 11], [13, 13]], "reuse_forwards": [6, 8, 10, 11, 12],
                                       "delta_dtype": "float32", "notes": {}}
    assert args.ddo_profile == parse(optimized).ddo_profile


@pytest.mark.parametrize("argv", [
    ["--block-cache-spans", "7-11"],
    ["--block-cache-reuse-forwards", "6"],
    ["--block-cache-spans", "7-11", "--block-cache-reuse-forwards", "0"],
    ["--block-cache-spans", "7-11,9", "--block-cache-reuse-forwards", "6"],
    ["--block-cache-spans", "7-11", "--block-cache-reuse-forwards", "6", "--inplace-residuals"],
])
def test_invalid_block_cache_controls_are_rejected(argv):
    with pytest.raises(SystemExit):
        parse(argv)
