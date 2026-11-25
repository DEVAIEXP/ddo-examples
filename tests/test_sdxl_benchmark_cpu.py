"""SDXL bench recipe: plans, runner parsers and stage verification, without a runner."""

import argparse
import importlib
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from benchmarks import image_suite as suite


def selection(case=None, family="runtime", platform="windows"):
    return argparse.Namespace(recipe="sdxl", family=family, case=case, platform=platform,
                              checkpoint=None, custom_blocks=None, nvme_resident_gib=1.5)


def test_plan_lists_the_three_windows_runtime_cases():
    plan = suite.build_plan(selection())
    assert tuple(plan["cases"]) == suite.SDXL_RUNTIME
    assert plan["custom_blocks"] is None and plan["checkpoint_revision"] == suite.RECIPES["sdxl"]["snapshot"]
    assert Path(plan["checkpoint"]).name == suite.RECIPES["sdxl"]["snapshot"]
    one_shot = plan["cases"]["one-shot-fast"]
    assert [stage["name"] for stage in one_shot["stages"]] == ["profile-1", "measure"]
    assert one_shot["profile"] == "sdxl-1024x1024-30steps-one-shot-fast"
    assert [stage["name"] for stage in plan["cases"]["official-resident"]["stages"]] == ["measure"]
    for family, platform in (("attention", "windows"), ("runtime", "linux")):
        with pytest.raises(ValueError, match="Windows runtime"):
            suite.build_plan(selection(family=family, platform=platform))
    with pytest.raises(ValueError, match="not an SDXL"):
        suite.build_plan(selection("low-ram-safe"))


@pytest.mark.parametrize("case_name", suite.SDXL_RUNTIME)
def test_commands_match_the_sdxl_runner_parsers(case_name, monkeypatch, tmp_path):
    import torch

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("parser initialized CUDA"))
    chosen = selection(case_name)
    chosen.checkpoint = tmp_path
    case = suite.build_plan(chosen)["cases"][case_name]
    recipe = suite.RECIPES["sdxl"]
    for stage in case["stages"]:
        command = stage["command"]
        runner = Path(command[3]).relative_to(suite.ROOT).with_suffix("")
        module = importlib.import_module(".".join(runner.parts))
        parsed = module.parse_args(command[4:] + ["--output-dir", "unused"])
        assert (parsed.width, parsed.height, parsed.steps, parsed.seed) == (1024, 1024, 30, 42)
        assert parsed.guidance_scale == 7.5 and parsed.dtype == "bfloat16" and parsed.model_variant is None
        assert parsed.negative_prompt == recipe["negative_prompt"] and parsed.local_files_only
        assert not any(getattr(parsed, name, False) for name in ("purge_before_run", "purge_after_run"))
        assert parsed.purge_before_transformer is False
        if case_name != "official-leaf":
            assert parsed.vae_resident and parsed.purge_after_text_encoder is False
            assert parsed.ddo_preset == case["preset"]
        if case_name == "one-shot-fast":
            assert parsed.ddo_profile == case["profile"]
            assert parsed.build_ddo_profile is (stage["name"] == "profile-1")


def phase_rows(*names):
    return [{"name": name, "elapsed_sec": 1.0, "peak_vram_gb": 1.0, "peak_vram_absolute_gb": 2.0,
             "peak_ram_gb": 3.0, "ram_metric": "rss",
             "memory_monitor": {"ram_metric": "rss", "samples": 2, "error_type": None}} for name in names]


def write_report(output, **extra):
    report = {
        "workload": {"width": 1024, "height": 1024, "steps_requested": 30, "seed": 42},
        "steps": phase_rows("denoise", "decode"), "status": "completed",
        "total_elapsed_sec": 20.0, "global_peak_vram_absolute_gb": 6.0, "global_peak_ram_gb": 6.0,
        "memory_monitor": {"ram_metric": "rss"}, "vae_decode_route": "resident", **extra,
    }
    (output / "metrics.json").write_text(json.dumps(report))
    Image.new("RGB", (1024, 1024)).save(output / "image.png")


def test_verifier_accepts_each_route_and_rejects_a_mismatched_one(tmp_path):
    recipe, cases = suite.RECIPES["sdxl"], suite.build_plan(selection())["cases"]
    resident = {name: {"route": "none"} for name in ("text_encoder", "text_encoder_2", "unet", "vae")}
    write_report(tmp_path, dynamic_offload_reports=resident)
    assert len(suite.verify_stage(recipe, cases["official-resident"], "measure", tmp_path, tmp_path)) == 2
    resident["unet"] = {"route": "dynamic_offload"}
    write_report(tmp_path, dynamic_offload_reports=resident)
    with pytest.raises(ValueError, match="resident none route"):
        suite.verify_stage(recipe, cases["official-resident"], "measure", tmp_path, tmp_path)

    linear = {"unet": {"route": "dynamic_offload",
                       "configuration": {"dynamic_offload_execution_mode": "linear_runtime"}}}
    write_report(tmp_path, dynamic_offload_reports=linear, ddo_profile={"status": "applied"})
    assert len(suite.verify_stage(recipe, cases["one-shot-fast"], "measure", tmp_path, tmp_path)) == 2

    write_report(tmp_path, offload={"offload_type": "leaf_level", "use_stream": True, "record_stream": False})
    assert len(suite.verify_stage(recipe, cases["official-leaf"], "measure", tmp_path, tmp_path)) == 2


def test_cli_rejects_sdxl_overrides(monkeypatch):
    for argv in (["--recipe", "sdxl", "--platform", "linux"], ["--recipe", "sdxl", "--family", "attention"],
                 ["--recipe", "qwen-image21", "--case", "official-resident"]):
        monkeypatch.setattr(sys, "argv", ["image_suite", *argv, "--list-cases"])
        with pytest.raises(SystemExit):
            suite.main(lambda *a: 0)
