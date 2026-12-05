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


@pytest.mark.parametrize("mode", ["vmm_fast_runtime", "vmm_runtime", "linear_runtime"])
def test_transformer_transport_defaults_preserve_other_routes(mode):
    from diffusers_dynamic_offloader import DynamicOffloadConfig

    parse([])
    module = sys.modules["scripts.minimax_h3.run_dynamic_modular_vmm"]
    config = DynamicOffloadConfig(execution_mode=mode, vmm_native_transport=False)
    selected = module.transformer_offload_config(config)
    assert selected.vmm_native_transport is (mode == "vmm_fast_runtime")
    assert config.vmm_native_transport is (mode == "vmm_fast_runtime")
    assert selected is config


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


def test_int8_simulation_is_opt_in_gets_its_own_profile_and_no_profile_build():
    optimized = ["--ddo-profile", "auto", "--text-encoder-read-layers-only", "--adaln-free-transformer"]
    assert parse(optimized).int8_simulation is None
    simulated = parse(optimized + ["--int8-simulation", "rowwise"])
    rotated = parse(optimized + ["--int8-simulation", "convrot256", "--int8-simulation-stats", "4"])
    assert parse(optimized + ["--int8-simulation", "convrot256_g128"]).int8_simulation == "convrot256_g128"
    assert simulated.int8_simulation == "rowwise" and rotated.int8_simulation_stats == 4
    assert len({simulated.ddo_profile, rotated.ddo_profile, parse(optimized).ddo_profile}) == 3
    for argv in (["--int8-simulation", "rowwise", "--build-ddo-profile", "--ddo-profile", "auto"],
                 ["--int8-simulation-stats", "4"], ["--int8-simulation", "rowwise", "--int8-simulation-stats", "0"],
                 ["--int8-simulation", "fp8"]):
        with pytest.raises(SystemExit):
            parse(argv)


def test_int8_simulation_targets_are_the_six_linears_of_every_main_block():
    import torch

    module = sys.modules["scripts.minimax_h3.run_dynamic_modular_vmm"]

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q, self.to_k, self.to_v = (torch.nn.Linear(4, 4, bias=False) for _ in range(3))
            self.to_out = torch.nn.ModuleList([torch.nn.Linear(4, 4, bias=False), torch.nn.Dropout(0.0)])

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = Attention()
            self.ff = torch.nn.Module()
            proj = torch.nn.Module()
            proj.proj = torch.nn.Linear(4, 16, bias=False)
            self.ff.net = torch.nn.ModuleList([proj, torch.nn.Dropout(0.0), torch.nn.Linear(8, 4, bias=False)])

    transformer = torch.nn.Module()
    transformer.transformer_blocks = torch.nn.ModuleList([Block(), Block()])
    transformer.refiner = Block()  # not a target
    targets = module.int8_simulation_targets(transformer)
    first = transformer.transformer_blocks[0]
    assert len(targets) == 12 and list(targets.values())[:6] == [
        first.attn.to_q.weight, first.attn.to_k.weight, first.attn.to_v.weight, first.attn.to_out[0].weight,
        first.ff.net[0].proj.weight, first.ff.net[2].weight]
    assert list(targets)[6] == "transformer_blocks.1.attn.to_q"
    assert all(target is not transformer.refiner.attn.to_q.weight for target in targets.values())
    del transformer.transformer_blocks[1].attn.to_v
    with pytest.raises(RuntimeError, match="attn.to_v"):
        module.int8_simulation_targets(transformer)


def test_int8_transformer_needs_a_converted_folder_and_the_adaln_table(tmp_path):
    folder = tmp_path / "int8"
    (folder / "transformer").mkdir(parents=True)
    base = ["--adaln-free-transformer", "--adaln-table", str(tmp_path / "t.safetensors"), "--ddo-profile", "auto"]
    with pytest.raises(SystemExit):  # not converted yet
        parse(base + ["--int8-transformer", str(folder)])
    (folder / "transformer" / "int8_quantization.json").write_text("{}")
    args = parse(base + ["--int8-transformer", str(folder)])
    assert args.int8_transformer == folder and args.ddo_profile != parse(base).ddo_profile
    for argv in (["--int8-transformer", str(folder)],
                 base + ["--int8-transformer", str(folder), "--int8-simulation", "rowwise"]):
        with pytest.raises(SystemExit):
            parse(argv)


def test_t2va_stays_the_default_and_rejects_references(tmp_path):
    from scripts.minimax_h3.run_diffusers_leaf import RECIPE_PROMPT

    args = parse([])
    assert args.workflow == "t2va" and args.prompt == RECIPE_PROMPT and args.reference_image == []
    image = tmp_path / "ref.png"
    image.write_bytes(b"png")
    with pytest.raises(SystemExit):
        parse(["--reference-image", str(image)])


def test_ref2va_needs_an_image_reference_and_an_explicit_prompt(tmp_path):
    image, audio = tmp_path / "ref.png", tmp_path / "song.wav"
    image.write_bytes(b"png")
    audio.write_bytes(b"wav")
    for argv in (["--workflow", "ref2va", "--prompt", "p"],
                 ["--workflow", "ref2va", "--prompt", "p", "--reference-audio", str(audio)],
                 ["--workflow", "ref2va", "--reference-image", str(image)],
                 ["--workflow", "ref2va", "--prompt", "p", "--reference-image", str(tmp_path / "missing.png")]):
        with pytest.raises(SystemExit):
            parse(argv)
    args = parse(["--workflow", "ref2va", "--prompt", "<Picture 1> sings.", "--reference-image", str(image),
                  "--reference-audio", str(audio), "--ddo-profile", "auto"])
    assert args.reference_image == [image] and args.reference_audio == [audio]
    t2va = parse(["--ddo-profile", "auto"])
    assert "ref2va" in args.ddo_profile and args.ddo_profile != t2va.ddo_profile


def test_ref2va_int8_reads_the_transformer_ref_partition(tmp_path):
    image = tmp_path / "ref.png"
    image.write_bytes(b"png")
    root = tmp_path / "int8"
    (root / "transformer").mkdir(parents=True)
    (root / "transformer" / "int8_quantization.json").write_text("{}")
    argv = ["--workflow", "ref2va", "--prompt", "p", "--reference-image", str(image), "--adaln-free-transformer",
            "--adaln-table", str(tmp_path / "t.safetensors"), "--int8-transformer", str(root)]
    with pytest.raises(SystemExit):  # only transformer/ was converted
        parse(argv)
    (root / "transformer_ref").mkdir()
    (root / "transformer_ref" / "int8_quantization.json").write_text("{}")
    assert parse(argv).int8_transformer == root
    module = __import__("scripts.minimax_h3.run_dynamic_modular_vmm", fromlist=["transformer_subfolder"])
    assert module.transformer_subfolder("ref2va") == "transformer_ref"
    assert module.transformer_subfolder("t2va") == "transformer"


def test_ref2va_setup_step_normalizes_image_then_audio_references_on_cpu():
    """The real custom-block setup step: plan resolution and normalized references, without CUDA or weights."""
    import importlib
    import torch
    from PIL import Image

    blocks = ROOT / "modular_diffusers" / "custom_blocks"
    sys.path.insert(0, str(blocks))
    setup_module = importlib.import_module("minimax_h3.before_encoder")
    references = importlib.import_module("minimax_h3.references")
    image = references.MiniMaxH3ImageReference(image=Image.new("RGB", (320, 180), (200, 120, 40)))
    audio = references.MiniMaxH3AudioReference(audio=torch.zeros(2, 48000 * 8), sample_rate=48000)
    pipe = setup_module.MiniMaxH3Ref2VASetupStep().init_pipeline()
    plan = pipe(references=[image, audio], height=704, width=1280, num_frames=124,
                output=["height", "width", "num_frames", "normalized_references"])
    assert (plan["height"], plan["width"], plan["num_frames"]) == (704, 1280, 124)
    kinds = [reference.kind for reference in plan["normalized_references"]]
    assert kinds == ["image", "audio"]
    assert not torch.cuda.is_initialized()


def test_expanded_key_value_heads_matches_grouped_attention_and_restores_the_default():
    """The ref2va text encoding repeats key/value heads instead of `enable_gqa`: same attention, restored after."""
    import torch
    from transformers.integrations import sdpa_attention

    from scripts.helpers.transformers_sdpa import expanded_key_value_heads

    class Module:
        num_key_value_groups = 4
        is_causal = True

    torch.manual_seed(0)
    query, key, value = torch.randn(1, 8, 16, 32), torch.randn(1, 2, 16, 32), torch.randn(1, 2, 16, 32)
    original = sdpa_attention.use_gqa_in_sdpa
    grouped, _ = sdpa_attention.sdpa_attention_forward(Module(), query, key, value, None)
    with expanded_key_value_heads():
        assert sdpa_attention.use_gqa_in_sdpa is not original
        expanded, _ = sdpa_attention.sdpa_attention_forward(Module(), query, key, value, None)
    assert sdpa_attention.use_gqa_in_sdpa is original
    assert torch.allclose(grouped, expanded, atol=1e-6)
