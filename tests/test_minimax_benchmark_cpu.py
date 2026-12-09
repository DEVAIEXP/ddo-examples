"""CPU contracts for the MiniMax-H3 1280x704 benchmark recipes; no model loading."""

import argparse
import json
import sys
from unittest import mock

import pytest

from benchmarks import image_suite as suite
from benchmarks import minimax_suite as minimax


def options(tmp_path, **overrides):
    values = {"platform": "windows", "recipe": minimax.RECIPE, "family": "runtime", "case": None,
              "checkpoint": tmp_path / minimax.SNAPSHOT, "custom_blocks": tmp_path / "blocks",
              "int8_checkpoint": None, "adaln_table": None, "output_root": tmp_path / "out",
              "sdnq_model_path": tmp_path / minimax.SDNQ_REVISION, "reference_image": None,
              "reference_audio": None, "reference_prompt_file": None}
    values.update(overrides)
    return argparse.Namespace(**values)


def converted_root(tmp_path):
    root = tmp_path / "int8"
    for partition in ("transformer", "transformer_ref"):
        (root / partition).mkdir(parents=True)
        (root / partition / "int8_quantization.json").write_text(json.dumps({"group_size": 128}))
    return root


def no_cuda(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA initialized"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def parse(command):
    name = next(name for name in ("run_diffusers_leaf", "run_dynamic_modular_sdnq", "run_dynamic_modular_vmm")
                if command[3].endswith(name + ".py"))
    # Import with "--help" in argv: the VMM runner skips its fresh-process bootstrap, so only parsing runs.
    with mock.patch.object(sys, "argv", ["runner", "--help"]):
        module = __import__(f"scripts.minimax_h3.{name}", fromlist=["parse_args"])
    return module.parse_args(command[4:])


def test_runtime_cases_run_unmodified_blocks_and_pair_the_mp4(tmp_path, monkeypatch):
    no_cuda(monkeypatch)
    plan = minimax.build_plan(suite, options(tmp_path))
    assert list(plan["cases"]) == list(minimax.RUNTIME_CASES)
    assert plan["cases"]["vmm-fast"]["mp4_reference_case"] == "official-leaf"
    for name, case in plan["cases"].items():
        assert [stage["name"] for stage in case["stages"]] == ["measure"]
        args = parse(case["stages"][0]["command"])
        assert (args.width, args.height, args.num_frames, args.steps, args.seed) == (1280, 704, 124, 20, 2236370900)
        assert args.prompt == minimax.PROMPT and args.local_files_only
        assert not (args.text_encoder_read_layers_only or args.adaln_free_transformer or args.rotary_without_concat)
        assert args.feed_forward_chunk_size == 0 and args.adaln_table is None
        if name == "vmm-fast":
            assert args.ddo_vmm_source_cache_gb == 24.625 and args.ddo_profile.startswith("minimax-h3-1280x704x124-")


def test_feature_cases_and_the_one_time_table_stage(tmp_path, monkeypatch):
    no_cuda(monkeypatch)
    converted = converted_root(tmp_path)
    plan = minimax.build_plan(suite, options(tmp_path, family="model-features", int8_checkpoint=converted))
    assert list(plan["cases"]) == list(minimax.FEATURE_CASES)
    stages = {name: [stage["name"] for stage in case["stages"]] for name, case in plan["cases"].items()}
    assert stages["exact-recipe"] == ["adaln-table", "measure"]
    assert all(value == ["measure"] for name, value in stages.items() if name != "exact-recipe")
    table_stage = parse(plan["cases"]["exact-recipe"]["stages"][0]["command"])
    assert (table_stage.width, table_stage.height, table_stage.steps) == (864, 480, 20)
    for name, case in plan["cases"].items():
        args = parse(case["stages"][-1]["command"])
        assert (args.width, args.height) == (1280, 704)
        assert args.feed_forward_chunk_size == args.normalization_chunk_size == 4096
        assert args.adaln_free_transformer and args.vae_resident_decoder and args.vae_denormalize_frames == 8
        assert str(args.adaln_table) == case["adaln_table"]
        assert (args.int8_transformer is not None) == (name in minimax.INT8_CASES) == name.endswith("-int8")
        assert (args.transformer_attention == "flash-attn2") == name.startswith("fast-recipe")
        assert (args.block_cache_delta_dtype == "same") == name.startswith("fast-recipe")
    table = minimax.default_table(tmp_path / "out", "windows")
    table.parent.mkdir(parents=True)
    table.write_bytes(b"saved table")
    again = minimax.build_plan(suite, options(tmp_path, family="model-features", int8_checkpoint=converted))
    assert all(len(case["stages"]) == 1 for case in again["cases"].values())


def test_feature_session_completes_without_the_cumulative_ltx_summary(tmp_path, monkeypatch):
    # The MiniMax family shares the "model-features" name with the cumulative LTX plans,
    # whose cases carry model_features/added_feature; MiniMax cases do not.
    no_cuda(monkeypatch)
    converted = converted_root(tmp_path)
    plan = minimax.build_plan(suite, options(tmp_path, family="model-features", int8_checkpoint=converted))
    assert not any("model_features" in case for case in plan["cases"].values())
    manifest = tmp_path / "session" / "manifest.json"
    manifest.parent.mkdir()
    state = {"identity": {"plan": plan}, "cases": {name: {"status": "pending"} for name in plan["cases"]}}

    def run(command, output, env):
        (output / "video.mp4").write_bytes(output.name.encode())
        return 0

    def verify(case, name, output, profile_dir):
        video = output / "video.mp4"
        return {str(video): suite.digest(video)}

    monkeypatch.setattr(suite, "measurement_summary", lambda artifacts: {"total_sec": 1.0})
    suite.execute_session(manifest, state, run, verify=verify)
    assert all(record["status"] == "completed" and record["summary"] == {"total_sec": 1.0}
               for record in state["cases"].values())


def test_int8_cases_default_to_the_hub_checkpoint(tmp_path):
    plan = minimax.build_plan(suite, options(tmp_path, family="model-features"))
    hub = "elismasilva/minimax_h3_int8_convrot256_g128"
    assert plan["cases"]["exact-recipe-int8"]["int8_checkpoint"] == hub
    command = plan["cases"]["exact-recipe-int8"]["stages"][-1]["command"]
    assert command[command.index("--int8-transformer") + 1] == hub
    assert plan["cases"]["exact-recipe"]["int8_checkpoint"] is None
    plan = minimax.build_plan(suite, options(tmp_path, family="model-features", case="fast-recipe"))
    assert list(plan["cases"]) == ["fast-recipe"]
    with pytest.raises(ValueError, match="not in the runtime family"):
        minimax.build_plan(suite, options(tmp_path, case="exact-recipe"))


def report_for(case, stage):
    command = next(row["command"] for row in case["stages"] if row["name"] == stage)
    width, height = int(minimax._option(command, "--width")), int(minimax._option(command, "--height"))
    features = case["adaln_table"] is not None
    leaf = case["routes"]["transformer"] == "official_diffusers_leaf"
    fast = "--block-cache-spans" in command
    controls = vars(parse(command))
    path_type = type(minimax.default_table("x", "windows"))
    controls = {key: (str(value) if isinstance(value, path_type)
                      else [str(item) for item in value] if isinstance(value, list) else value)
                for key, value in controls.items()}
    report = {
        "status": "completed", "memory_monitor": {"ram_metric": "rss"}, "requested_controls": controls,
        "workload": {"prompt": case["prompt"], "width_actual": width, "height_actual": height,
                     "num_frames_actual": 124, "steps_requested": 20, "seed": 2236370900, "dtype": "bfloat16"},
        "denoise_callbacks": [{"step": i + 1, "callback_interval_sec": 1.0} for i in range(19)],
        "nvidia_pcie_links": [{"width": 16, "width_max": 16, "reduced_width": False}],
        "standby_purges": {"before_run": {"result": {"purged": False}}},
        "steps": [{"name": name, "elapsed_sec": 1.0}
                  for name in ("encode", "denoise", "decode_video", "decode_audio", "save_video")],
        "total_elapsed_sec": 10.0, "global_peak_vram_absolute_gb": 7.0, "global_peak_ram_gb": 27.0,
        "transformer_class": "MiniMaxH3Transformer3DModel" if leaf else "MiniMaxH3SplitAdaLNTransformer3DModel",
        "vae_decode_route": "diffusers_leaf" if leaf else "resident_decoder",
        "dynamic_offload_reports": {"transformer": {"runtime": {"vmm": {key: 0 for key in minimax.CLEAN_COUNTERS}}}},
    }
    if case["workflow"] == "ref2va":
        report["workload"].update(task="reference2video_audio", references=case["references"])
    if case["routes"]["transformer"] == "vmm_fast_runtime":
        report.update(workflow=case["workflow"],
                      transformer_subfolder="transformer_ref" if case["workflow"] == "ref2va" else "transformer")
    if fast:
        report["block_cache"] = {"skipped_block_calls": 112, "missing_delta": []}
    if case["int8_checkpoint"]:
        report["int8_quantization"] = {"group_size": 128}
    if controls["transformer_attention"] != "default":
        report["transformer_attention"] = {"requested": controls["transformer_attention"], "applied": True}
    if features:
        report["adaln_precompute"] = {"action": "computed_and_saved" if stage == "adaln-table" else "loaded"}
    return report


@pytest.mark.parametrize("mutation", [None, "pcie", "mismatch", "table", "forwards", "chunk", "frames", "cache",
                                      "workflow"])
def test_measurement_evidence(tmp_path, monkeypatch, mutation):
    no_cuda(monkeypatch)
    converted = converted_root(tmp_path)
    plan = minimax.build_plan(suite, options(tmp_path, family="model-features", int8_checkpoint=converted))
    case = plan["cases"]["fast-recipe-int8"]
    case["ffprobe"] = "ffprobe"
    Path = type(tmp_path)
    Path(case["adaln_table"]).parent.mkdir(parents=True, exist_ok=True)
    Path(case["adaln_table"]).write_bytes(b"table")
    report = report_for(case, "measure")
    if mutation == "pcie": report["nvidia_pcie_links"][0]["reduced_width"] = True
    if mutation == "mismatch": report["dynamic_offload_reports"]["transformer"]["runtime"]["vmm"]["fast_execution_plan_mismatches"] = 3
    if mutation == "table": report["adaln_precompute"]["action"] = "computed_and_saved"
    if mutation == "forwards": report["denoise_callbacks"].pop()
    if mutation == "chunk": report["requested_controls"]["feed_forward_chunk_size"] = 0
    if mutation == "cache": report["block_cache"]["skipped_block_calls"] = 0
    if mutation == "workflow": report["workflow"] = "ref2va"
    output = tmp_path / "output"
    output.mkdir()
    (output / "metrics.json").write_text(json.dumps(report))
    (output / "video.mp4").write_bytes(b"fixture; ffprobe is mocked")
    monkeypatch.setattr(minimax.subprocess, "check_output", lambda *a, **k: json.dumps({"streams": [
        {"codec_type": "video", "width": 1280, "height": 704, "nb_frames": "123" if mutation == "frames" else "124"},
        {"codec_type": "audio"}]}))
    if mutation:
        with pytest.raises(ValueError):
            minimax.verify_stage(suite, case, "measure", output, output / "profiles")
    else:
        receipts = minimax.verify_stage(suite, case, "measure", output, output / "profiles")
        assert {Path(name).name for name in receipts} == {"metrics.json", "video.mp4"}


def test_sdnq_cases_calibrate_their_own_profile_and_table(tmp_path, monkeypatch):
    no_cuda(monkeypatch)
    plan = minimax.build_plan(suite, options(tmp_path, family="precision"))
    assert list(plan["cases"]) == list(minimax.SDNQ_CASES)
    assert plan["sdnq_revision"] == minimax.SDNQ_REVISION
    exact, fast = plan["cases"]["sdnq-int8-exact"], plan["cases"]["sdnq-int8-fast"]
    assert [s["name"] for s in exact["stages"]] == ["adaln-table", "profile-1", "profile-2", "measure"]
    assert [s["name"] for s in fast["stages"]] == ["profile-1", "profile-2", "measure"]
    assert exact["adaln_table"] == str(minimax.default_table(tmp_path / "out", "windows"))
    assert exact["routes"] == {"transformer": "sdnq_runtime", "encoder": "diffusers_leaf", "vae": "resident_decoder"}
    for case in (exact, fast):
        for stage in case["stages"]:
            args = parse(stage["command"])
            assert args.ddo_preset == "one_shot_fast" and str(args.sdnq_model_path) == case["sdnq_checkpoint"]
            assert args.adaln_free_transformer and args.feed_forward_chunk_size == 4096
            assert args.build_ddo_profile == (stage["name"] == "profile-1")
            assert args.validate_ddo_profile == (stage["name"] == "profile-2")
            assert args.ddo_profile == (None if stage["name"] == "adaln-table" else case["profile"])
            cached = case is fast and stage["name"] in ("adaln-table", "measure")
            assert (args.block_cache_policy is not None) == cached
            assert (args.transformer_attention == "flash-attn2") == (case is fast)


@pytest.mark.parametrize("stage", ["profile-2", "measure"])
def test_sdnq_evidence_requires_the_packed_runtime_and_its_profile(tmp_path, monkeypatch, stage):
    no_cuda(monkeypatch)
    case = minimax.build_plan(suite, options(tmp_path, family="precision"))["cases"]["sdnq-int8-exact"]
    case["ffprobe"] = "ffprobe"
    Path = type(tmp_path)
    Path(case["adaln_table"]).parent.mkdir(parents=True, exist_ok=True)
    Path(case["adaln_table"]).write_bytes(b"table")
    report = report_for(case, stage)
    report["requested_controls"]["sdnq_model_path"] = case["sdnq_checkpoint"]
    if stage != "measure":
        report["denoise_callbacks"] = report["denoise_callbacks"][:2]
        report["adaln_precompute"]["action"] = "computed"
        report["steps"] = [{"name": "encode", "elapsed_sec": 1.0}, {"name": "denoise", "elapsed_sec": 1.0}]
    report.update(runtime="sdnq_runtime", quantization_recipe={"quant_method": "sdnq", "weights_dtype": "int8"},
                  quantized_backend={"sdnq_module_count": 300},
                  dynamic_offload_reports={"transformer": {"route": "dynamic_offload", "configuration": {
                      "dynamic_offload_execution_mode": "sdnq_runtime"}}})
    output = tmp_path / "output"
    output.mkdir()
    (output / "metrics.json").write_text(json.dumps(report))
    if stage == "measure":
        (output / "video.mp4").write_bytes(b"fixture; ffprobe is mocked")
    monkeypatch.setattr(minimax.subprocess, "check_output", lambda *a, **k: json.dumps({"streams": [
        {"codec_type": "video", "width": 1280, "height": 704, "nb_frames": "124"}, {"codec_type": "audio"}]}))
    checked = []
    monkeypatch.setattr(minimax.suite_sdnq(), "verify_profile", lambda *a: checked.append(a[2]))
    receipts = minimax.verify_stage(suite, case, stage, output, output / "profiles")
    assert checked == [stage] and len(receipts) == (2 if stage == "measure" else 1)
    report["dynamic_offload_reports"]["transformer"]["configuration"]["dynamic_offload_execution_mode"] = "vmm_fast"
    (output / "metrics.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="packed SDNQ runtime"):
        minimax.verify_stage(suite, case, stage, output, output / "profiles")


def test_controller_dispatch_and_mp4_pairing_are_wired():
    source = (suite.ROOT / "benchmarks/run_benchmark.py").read_text(encoding="utf-8")
    assert "if selected.recipe == minimax_suite.RECIPE:" in source
    source = (suite.ROOT / "benchmarks/image_suite.py").read_text(encoding="utf-8")
    assert 'summary["mp4_sha256_matches_reference"] = videos[0] == videos[1]' in source


def reference_media(tmp_path):
    media = {"reference_image": tmp_path / "image.png", "reference_audio": tmp_path / "audio.wav",
             "reference_prompt_file": tmp_path / "prompt.txt"}
    media["reference_image"].write_bytes(b"image")
    media["reference_audio"].write_bytes(b"audio")
    media["reference_prompt_file"].write_text("subject_definitions:\n<Picture 1> ...\n", encoding="utf-8")
    return media


def test_reference_cases_need_user_media_and_keep_their_own_chunks(tmp_path, monkeypatch):
    no_cuda(monkeypatch)
    with pytest.raises(ValueError, match="--reference-image, --reference-audio, --reference-prompt-file"):
        minimax.build_plan(suite, options(tmp_path, family="reference"))
    with pytest.raises(ValueError, match="Reference media not found"):
        minimax.build_plan(suite, options(tmp_path, family="reference", reference_image=tmp_path / "none.png",
                                          reference_audio=tmp_path / "none.wav",
                                          reference_prompt_file=tmp_path / "none.txt"))
    media = reference_media(tmp_path)
    hub = minimax.build_plan(suite, options(tmp_path, family="reference", **media))
    assert hub["cases"]["ref2va-exact-int8"]["int8_checkpoint"] == "elismasilva/minimax_h3_int8_convrot256_g128"
    converted = converted_root(tmp_path)
    plan = minimax.build_plan(suite, options(tmp_path, family="reference", int8_checkpoint=converted, **media))
    assert list(plan["cases"]) == list(minimax.REFERENCE_CASES)
    table = minimax.default_table(tmp_path / "out", "windows", "ref2va")
    assert table.name == "ref2va_124f_20grid.safetensors"
    stages = {name: [stage["name"] for stage in case["stages"]] for name, case in plan["cases"].items()}
    assert stages == {"ref2va-exact": ["adaln-table", "measure"], "ref2va-exact-int8": ["measure"]}
    for name, case in plan["cases"].items():
        args = parse(case["stages"][-1]["command"])
        assert args.workflow == "ref2va" and args.prompt == media["reference_prompt_file"].read_text(encoding="utf-8")
        assert args.reference_image == [media["reference_image"].resolve()]
        assert args.reference_audio == [media["reference_audio"].resolve()]
        assert str(args.adaln_table) == case["adaln_table"] == str(table)
        chunk = 2048 if name.endswith("-int8") else 4096
        assert args.feed_forward_chunk_size == args.normalization_chunk_size == case["chunk_rows"] == chunk
        assert (args.int8_transformer is not None) == name.endswith("-int8")
        assert args.transformer_attention == "default" and args.block_cache_policy is None
    assert minimax.int8_record(converted, "reference").parent.name == "transformer_ref"
    assert minimax.int8_record(converted, "model-features").parent.name == "transformer"


@pytest.mark.parametrize("mutation", [None, "workflow", "references", "chunk"])
def test_reference_evidence(tmp_path, monkeypatch, mutation):
    no_cuda(monkeypatch)
    plan = minimax.build_plan(suite, options(tmp_path, family="reference", int8_checkpoint=converted_root(tmp_path),
                                             **reference_media(tmp_path)))
    case = plan["cases"]["ref2va-exact-int8"]
    case["ffprobe"] = "ffprobe"
    Path = type(tmp_path)
    Path(case["adaln_table"]).parent.mkdir(parents=True, exist_ok=True)
    Path(case["adaln_table"]).write_bytes(b"table")
    report = report_for(case, "measure")
    if mutation == "workflow": report["transformer_subfolder"] = "transformer"
    if mutation == "references": report["workload"]["references"] = report["workload"]["references"][:1]
    if mutation == "chunk": report["requested_controls"]["feed_forward_chunk_size"] = 4096
    output = tmp_path / "output"
    output.mkdir()
    (output / "metrics.json").write_text(json.dumps(report))
    (output / "video.mp4").write_bytes(b"fixture; ffprobe is mocked")
    monkeypatch.setattr(minimax.subprocess, "check_output", lambda *a, **k: json.dumps({"streams": [
        {"codec_type": "video", "width": 1280, "height": 704, "nb_frames": "124"}, {"codec_type": "audio"}]}))
    if mutation:
        with pytest.raises(ValueError):
            minimax.verify_stage(suite, case, "measure", output, output / "profiles")
    else:
        assert len(minimax.verify_stage(suite, case, "measure", output, output / "profiles")) == 2


def test_attention_cases_swap_only_the_kernel_of_the_fast_recipes(tmp_path, monkeypatch):
    no_cuda(monkeypatch)
    converted = converted_root(tmp_path)
    features = minimax.build_plan(suite, options(tmp_path, family="model-features", int8_checkpoint=converted))
    plan = minimax.build_plan(suite, options(tmp_path, family="attention", int8_checkpoint=converted))
    assert list(plan["cases"]) == list(minimax.ATTENTION_CASES)
    assert [stage["name"] for stage in plan["cases"]["fast-recipe-sage"]["stages"]] == ["adaln-table", "measure"]
    for name, case in plan["cases"].items():
        base = "fast-recipe-int8" if "-int8-" in name else "fast-recipe"
        command = case["stages"][-1]["command"]
        expected = list(features["cases"][base]["stages"][-1]["command"])
        expected[expected.index("--transformer-attention") + 1] = minimax.ATTENTION_BY_CASE[name]
        assert command == expected
        args = parse(command)
        assert args.transformer_attention == minimax.ATTENTION_BY_CASE[name]
        assert (args.int8_transformer is not None) == (name in minimax.INT8_CASES) == ("-int8-" in name)
        assert args.block_cache_policy is not None and case["routes"]["transformer"] == "vmm_fast_runtime"
    plan = minimax.build_plan(suite, options(tmp_path, family="attention", case="fast-recipe-sol-attn"))
    assert list(plan["cases"]) == ["fast-recipe-sol-attn"]


@pytest.mark.parametrize("mutation", [None, "kernel", "not-applied"])
def test_attention_evidence_requires_the_applied_kernel(tmp_path, monkeypatch, mutation):
    no_cuda(monkeypatch)
    plan = minimax.build_plan(suite, options(tmp_path, family="attention", int8_checkpoint=converted_root(tmp_path)))
    case = plan["cases"]["fast-recipe-int8-sage"]
    case["ffprobe"] = "ffprobe"
    Path = type(tmp_path)
    Path(case["adaln_table"]).parent.mkdir(parents=True, exist_ok=True)
    Path(case["adaln_table"]).write_bytes(b"table")
    report = report_for(case, "measure")
    if mutation == "kernel": report["requested_controls"]["transformer_attention"] = "flash-attn2"
    if mutation == "not-applied": report["transformer_attention"]["applied"] = False
    output = tmp_path / "output"
    output.mkdir()
    (output / "metrics.json").write_text(json.dumps(report))
    (output / "video.mp4").write_bytes(b"fixture; ffprobe is mocked")
    monkeypatch.setattr(minimax.subprocess, "check_output", lambda *a, **k: json.dumps({"streams": [
        {"codec_type": "video", "width": 1280, "height": 704, "nb_frames": "124"}, {"codec_type": "audio"}]}))
    if mutation:
        with pytest.raises(ValueError):
            minimax.verify_stage(suite, case, "measure", output, output / "profiles")
    else:
        assert len(minimax.verify_stage(suite, case, "measure", output, output / "profiles")) == 2


def test_hub_int8_source_is_frozen_to_the_family_partition(tmp_path):
    plan = minimax.build_plan(suite, options(tmp_path, family="model-features"))
    snapshot = tmp_path / "snapshot"
    calls = []
    minimax.resolve_int8_source(plan, "model-features", resolver=lambda source: calls.append(source) or snapshot)
    assert calls == ["elismasilva/minimax_h3_int8_convrot256_g128"]
    case = plan["cases"]["exact-recipe-int8"]
    assert case["int8_checkpoint"] == str(snapshot)
    assert all(stage["command"][stage["command"].index("--int8-transformer") + 1] == str(snapshot)
               for stage in case["stages"] if "--int8-transformer" in stage["command"])
    assert plan["hub_model_sources"] == {"elismasilva/minimax_h3_int8_convrot256_g128": str(snapshot)}


def test_local_int8_folder_is_not_resolved_again(tmp_path):
    converted = converted_root(tmp_path)
    plan = minimax.build_plan(suite, options(tmp_path, family="model-features", int8_checkpoint=converted))
    minimax.resolve_int8_source(plan, "model-features", resolver=lambda source: pytest.fail("no Hub call"))
    assert plan["cases"]["exact-recipe-int8"]["int8_checkpoint"] == str(converted.resolve())
    assert "hub_model_sources" not in plan
