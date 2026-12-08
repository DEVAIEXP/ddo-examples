"""LTX-2.3 video INT8 transformer: converter targets and runner controls (CPU only, no weights)."""

import importlib
import json
import re
import sys

import pytest

BLOCK_LINEARS = [f"{attention}.{projection}"
                 for attention in ("attn1", "attn2", "audio_attn1", "audio_attn2", "audio_to_video_attn",
                                   "video_to_audio_attn")
                 for projection in ("to_q", "to_k", "to_v", "to_out.0")]
BLOCK_LINEARS += [f"{feed_forward}.net.{layer}" for feed_forward in ("ff", "audio_ff") for layer in ("0.proj", "2")]
KEPT_LINEARS = ["attn1.to_gate_logits", "audio_to_video_attn.to_gate_logits", "scale_shift_table"]
TOP_LEVEL_LINEARS = ["proj_in", "audio_proj_in", "proj_out", "time_embed.linear", "prompt_adaln.linear",
                     "av_cross_attn_video_scale_shift.linear", "time_embed.emb.timestep_embedder.linear_1"]


def test_converter_targets_the_attention_and_feed_forward_linears_only():
    from scripts.ltx2_video.convert_int8_transformer import INT8_TARGETS, LINEARS_PER_BLOCK

    patterns = [re.compile(pattern) for pattern in INT8_TARGETS]

    def targeted(name):
        return any(pattern.fullmatch(name) for pattern in patterns)

    assert LINEARS_PER_BLOCK == len(BLOCK_LINEARS) == 28
    for block in (0, 47):
        assert all(targeted(f"transformer_blocks.{block}.{name}") for name in BLOCK_LINEARS)
        assert not any(targeted(f"transformer_blocks.{block}.{name}") for name in KEPT_LINEARS)
    assert not any(targeted(name) for name in TOP_LEVEL_LINEARS)


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["CPU-parser-check", "--help"])
    return importlib.import_module("scripts.ltx2_video.run_dynamic_modular_vmm_distilled")


@pytest.fixture
def converted(tmp_path):
    root = tmp_path / "int8"
    (root / "transformer").mkdir(parents=True)
    (root / "transformer" / "int8_quantization.json").write_text(json.dumps({"group_size": 128}))
    return root


def test_int8_transformer_is_parsed_and_reported(runner, converted):
    args = runner.parse_args(["--int8-transformer", str(converted)])
    assert args.int8_transformer == converted
    plan = runner.describe_plan(args)
    assert plan["transformer_weight_format_requested"] == "int8_w8a8_g128"
    assert plan["int8_transformer"] == str(converted)
    assert runner.parse_args([]).int8_transformer is None
    # The run writes the plan and the requested controls to metrics.json.
    saved = json.loads(json.dumps({**plan, "requested_controls": runner.requested_controls(args)}))
    assert saved["requested_controls"]["int8_transformer"] == str(converted)


def test_int8_transformer_config_keeps_the_payload_without_a_profile(runner, converted):
    from types import SimpleNamespace

    from diffusers_dynamic_offloader import DynamicOffloadConfig

    args = SimpleNamespace(int8_transformer=converted, transformer_fp8_weight_only=False,
                           fp8_group_offload_control=False)
    config = runner.build_transformer_config(args, DynamicOffloadConfig(profile_name="saved", build_profile=True))
    assert config.vmm_module_pattern == ".*" and config.vmm_float8_weight_only is False
    assert config.vmm_native_transport is True and config.profile_name is None and config.build_profile is False


@pytest.mark.parametrize("extra", [
    ["--transformer-fp8-weight-only"],
    ["--model-path", "some/transformer"],
    ["--lora", "some/lora"],
])
def test_int8_transformer_rejects_other_transformer_routes(runner, converted, extra):
    with pytest.raises(SystemExit):
        runner.parse_args(["--int8-transformer", str(converted)] + extra)


def test_int8_transformer_needs_a_converted_folder(runner, tmp_path):
    (tmp_path / "empty" / "transformer").mkdir(parents=True)
    with pytest.raises(SystemExit):
        runner.parse_args(["--int8-transformer", str(tmp_path / "empty")])


def test_int8_transformer_is_hidden_on_the_linear_entry(monkeypatch, converted):
    monkeypatch.setattr(sys, "argv", ["CPU-parser-check", "--help"])
    linear = importlib.import_module("scripts.ltx2_video.run_dynamic_modular_distilled")
    with pytest.raises(SystemExit):
        linear.parse_args(["--int8-transformer", str(converted)])


def test_int8_transformer_accepts_the_hub_repository_without_downloading_at_parse(runner):
    from scripts.helpers.model_sources import LTX_VIDEO_INT8

    assert runner.parse_args(["--int8-transformer"]).int8_transformer == LTX_VIDEO_INT8
    args = runner.parse_args(["--int8-transformer", "someone/other-int8"])
    assert args.int8_transformer == "someone/other-int8"
    assert runner.describe_plan(args)["int8_transformer"] == "someone/other-int8"
    with pytest.raises(SystemExit):
        runner.parse_args(["--int8-transformer", "missing-folder"])


def test_int8_transformer_hub_id_resolves_to_a_converted_snapshot_before_loading(runner, converted, monkeypatch):
    import scripts.helpers.model_sources as sources

    seen = []

    def snapshot(source, *, local_files_only=False):
        seen.append((source, local_files_only))
        return converted

    monkeypatch.setattr(sources, "resolve_model_source", snapshot)
    args = runner.parse_args(["--int8-transformer", "--local-files-only"])
    # `run` resolves the Hub ID first; stop at the first heavy import that follows.
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError):
        runner.run(args)
    assert seen == [(sources.LTX_VIDEO_INT8, True)] and args.int8_transformer == converted
