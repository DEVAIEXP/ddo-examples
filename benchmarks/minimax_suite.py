"""MiniMax-H3 1280x704 recipes on the shared resumable benchmark controller.

These families reproduce the tables of docs/benchmarks/minimax-h3.md:

- `runtime`: the official Diffusers Leaf control and DDO `vmm_fast`, both with unmodified custom blocks (no model
  option); they are expected to write the same MP4.
- `model-features`: DDO `vmm_fast` with the exact recipe, the experimental INT8 transformer, the fast recipe and the
  fast recipe with the INT8 transformer.
- `precision`: the saved third-party SDNQ INT8 transformer (`OzzyGT/MiniMax_H3_sdnq_dynamic_8bit`) on DDO's
  `sdnq_runtime` with the same exact and fast options, for comparison with the INT8 rows. Each case first builds and
  validates its own SDNQ profile with two forwards.
- `attention`: the fast recipe, in BF16 and with the experimental INT8 transformer, with SageAttention
  (`--transformer-attention sage`, needs the `sage` extra) or the bundled Sol-Attn sparse kernel (`sol-attn`, needs the
  `flash-attn` and `kernels` extras) instead of FlashAttention 2. Sol-Attn generates a different scene; its rows are
  kept for comparison only.
- `reference`: the `ref2va` workflow (`transformer_ref` partition) with the exact-recipe options, in BF16 and with the
  experimental INT8 transformer. The reference image, the reference audio and the prompt are user media passed on the
  command line (`--reference-image`, `--reference-audio`, `--reference-prompt-file`); the recipe ships none. The BF16
  case keeps 4096-row chunks like the `t2va` rows; the INT8 case uses 2048-row chunks, because with 4096 its ref2va
  denoise overflowed the 8 GB card (forwards of 477-632 s instead of about 190 s). The BF16 forward time did not
  change between 4096, 2048 and 1024 rows, but its output is only bitwise reproducible with the chunk it was measured
  with, so each case keeps its own.

Every feature, attention, SDNQ and reference case loads a saved AdaLN table. When the table file does not exist yet,
the first such case gets an `adaln-table` stage that computes and saves it in a short 864x480 run of the same grid
(the table depends on the timestep grid, not on the frame size); the measured stages then load it. The SDNQ checkpoint keeps the original
fingerprint tensors of the table identity (`norm_out.linear.bias`, `time_embedder.linear_2.bias`), so all cases share
one table file. The `transformer_ref` partition has its own table file, shared by the BF16 and INT8 reference cases.
"""

import argparse
from importlib import metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

RECIPE = "minimax-h3-1280"
MODEL = "MiniMaxAI/MiniMax-H3"
SNAPSHOT = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
BLOCKS_REVISION = "68aca18b802ea93b7a920289437870f78d953d00"
PROMPT = ("integrated_multimodal_description: Static medium close-up of a woman sitting at a kitchen table in soft "
          "morning window light, looking at the camera and speaking calmly in English about her plans for the day. "
          "Her face, hands and a steaming mug stay in frame; the background is a softly blurred kitchen. Only her "
          "voice and a faint room tone are heard.")
WIDTH, HEIGHT, FRAMES, GRID_POINTS, SEED = 1280, 704, 124, 20, 2236370900
FORWARDS = GRID_POINTS - 1
TABLE_SIZE = (864, 480)
SOURCE_CACHE_GB = "24.625"
CHUNK_ROWS = "4096"
RUNTIME_CASES = ("official-leaf", "vmm-fast")
FEATURE_CASES = ("exact-recipe", "exact-recipe-int8", "fast-recipe", "fast-recipe-int8")
EXACT_OPTIONS = ("--text-encoder-read-layers-only", "--adaln-free-transformer", "--vae-resident-decoder",
                 "--vae-offload-decoded-chunks", "--vae-denormalize-frames", "8", "--rotary-without-concat",
                 "--feed-forward-chunk-size", CHUNK_ROWS, "--normalization-chunk-size", CHUNK_ROWS)
ATTENTION_OPTIONS = ("--transformer-attention", "flash-attn2")
CACHE_OPTIONS = ("--block-cache-spans", "3-16", "--block-cache-reuse-forwards", "7-14",
                 "--block-cache-delta-dtype", "same")
FAST_OPTIONS = ATTENTION_OPTIONS + CACHE_OPTIONS
SDNQ_MODEL = "OzzyGT/MiniMax_H3_sdnq_dynamic_8bit"
SDNQ_REVISION = "6a7e67d658879eb0df9a093a42689e75e1891521"
SDNQ_CASES = ("sdnq-int8-exact", "sdnq-int8-fast")
REFERENCE_CASES = ("ref2va-exact", "ref2va-exact-int8")
ATTENTION_BY_CASE = {"fast-recipe-sage": "sage", "fast-recipe-sol-attn": "sol-attn",
                     "fast-recipe-int8-sage": "sage", "fast-recipe-int8-sol-attn": "sol-attn"}
ATTENTION_CASES = tuple(ATTENTION_BY_CASE)
INT8_CASES = ("exact-recipe-int8", "fast-recipe-int8", "fast-recipe-int8-sage", "fast-recipe-int8-sol-attn",
              "ref2va-exact-int8")
REFERENCE_CHUNK_ROWS = {"ref2va-exact": CHUNK_ROWS, "ref2va-exact-int8": "2048"}
FAMILIES = {"runtime": RUNTIME_CASES, "model-features": FEATURE_CASES, "attention": ATTENTION_CASES,
            "precision": SDNQ_CASES, "reference": REFERENCE_CASES}
SDNQ_PROFILE_GRID_POINTS = 3  # run_dynamic_modular_sdnq.PROFILE_GRID_POINTS: two forwards per profile stage
DESCRIPTIONS = {
    "official-leaf": "Official Diffusers Leaf, unmodified blocks, Leaf VAE (reference)",
    "vmm-fast": "DDO vmm_fast, unmodified blocks, Leaf VAE; same MP4 as official-leaf expected",
    "exact-recipe": "DDO vmm_fast + exact custom-block options + 4096-row chunks, resident VAE decoder",
    "exact-recipe-int8": "exact-recipe + experimental INT8 transformer (approximate)",
    "fast-recipe": "exact-recipe + FlashAttention 2 + block step cache 3-16 @ 7-14 (approximate)",
    "fast-recipe-int8": "fast-recipe + experimental INT8 transformer (approximate)",
    "fast-recipe-sage": "fast-recipe with SageAttention instead of FlashAttention 2 (approximate)",
    "fast-recipe-sol-attn": "fast-recipe with Sol-Attn instead of FlashAttention 2 (different scene; comparison only)",
    "fast-recipe-int8-sage": "fast-recipe-int8 with SageAttention instead of FlashAttention 2 (approximate)",
    "fast-recipe-int8-sol-attn": ("fast-recipe-int8 with Sol-Attn instead of FlashAttention 2 (different scene; "
                                  "comparison only)"),
    "sdnq-int8-exact": "saved SDNQ INT8 transformer on DDO sdnq_runtime + exact-recipe options (approximate)",
    "sdnq-int8-fast": "sdnq-int8-exact + FlashAttention 2 + block step cache 3-16 @ 7-14 (approximate)",
    "ref2va-exact": "ref2va (transformer_ref) on DDO vmm_fast + exact-recipe options, 4096-row chunks",
    "ref2va-exact-int8": "ref2va-exact + experimental INT8 transformer, 2048-row chunks (approximate)",
}
CLEAN_COUNTERS = ("fast_fault_failures", "fast_execution_plan_mismatches", "fast_execution_backing_failures",
                  "fast_native_transport_source_read_failures")


def default_table(output_root, platform, workflow="t2va"):
    return Path(output_root).resolve() / platform / RECIPE / "adaln_tables" / f"{workflow}_124f_20grid.safetensors"


def resolve_int8_source(plan, family, resolver=None):
    """Freeze a Hub INT8 source to a local snapshot holding only the family's partition."""
    from scripts.helpers.model_sources import is_hub_id, resolve_model_source

    sources = {case["int8_checkpoint"] for case in plan["cases"].values() if case["int8_checkpoint"]}
    hub = [source for source in sources if is_hub_id(source)]
    if not hub:
        return
    subfolder = "transformer_ref" if family == "reference" else "transformer"
    resolver = resolver or (lambda source: resolve_model_source(
        source, allow_patterns=[f"{subfolder}/*", "*.md", "LICENSE*", "NOTICE*"]))
    resolved = {source: str(resolver(source)) for source in hub}
    for case in plan["cases"].values():
        if case["int8_checkpoint"] in resolved:
            local = resolved[case["int8_checkpoint"]]
            for stage in case["stages"]:
                command = stage["command"]
                if "--int8-transformer" in command:
                    command[command.index("--int8-transformer") + 1] = local
            case["int8_checkpoint"] = local
    plan["hub_model_sources"] = {**plan.get("hub_model_sources", {}), **resolved}


def int8_record(root, family):
    """The conversion record of the partition the family runs."""
    return Path(root) / ("transformer_ref" if family == "reference" else "transformer") / "int8_quantization.json"


def sdnq_profile(name):
    return f"{RECIPE}-{name}"


def suite_sdnq():
    """The shared SDNQ profile checks (a dense or VMM profile cannot stand in for an SDNQ one)."""
    if __package__:
        from . import sdnq_suite
    else:
        import sdnq_suite
    return sdnq_suite


def _set_value(command, flag, value):
    command = list(command)
    command[command.index(flag) + 1] = value
    return command


def build_plan(suite, args):
    checkpoint = Path(args.checkpoint or suite.hub_snapshot(MODEL, SNAPSHOT)).resolve()
    blocks = Path(args.custom_blocks or suite.ROOT / "modular_diffusers/custom_blocks/minimax_h3").resolve()
    precision = args.family == "precision"
    reference = args.family == "reference"
    table = Path(args.adaln_table or default_table(args.output_root, args.platform,
                                                   "ref2va" if reference else "t2va")).resolve()
    prompt, reference_options, references = PROMPT, [], []
    if reference:
        missing = [flag for flag, value in (("--reference-image", args.reference_image),
                                            ("--reference-audio", args.reference_audio),
                                            ("--reference-prompt-file", args.reference_prompt_file)) if value is None]
        if missing:
            raise ValueError(f"The reference family needs your own media: pass {', '.join(missing)}.")
        image, audio = Path(args.reference_image).resolve(), Path(args.reference_audio).resolve()
        absent = [str(path) for path in (image, audio, Path(args.reference_prompt_file)) if not path.is_file()]
        if absent:
            raise ValueError(f"Reference media not found: {', '.join(absent)}")
        prompt = Path(args.reference_prompt_file).read_text(encoding="utf-8")
        reference_options = ["--workflow", "ref2va", "--reference-image", str(image), "--reference-audio", str(audio)]
        references = [{"kind": "image", "path": str(image)}, {"kind": "audio", "path": str(audio)}]
    sdnq_checkpoint = (Path(args.sdnq_model_path or suite.hub_snapshot(SDNQ_MODEL, SDNQ_REVISION)).resolve()
                       if precision else None)
    names = FAMILIES[args.family]
    if args.case:
        if args.case not in names:
            raise ValueError(f"{args.case} is not in the {args.family} family")
        names = (args.case,)
    from scripts.helpers.model_sources import MINIMAX_H3_INT8, source_argument

    int8 = [name for name in names if name in INT8_CASES]
    # Without --int8-checkpoint the INT8 cases use the published Hub repository; main() freezes it to a local
    # snapshot of the family's partition before the identity checks.
    int8_source = source_argument(args.int8_checkpoint or MINIMAX_H3_INT8) if int8 else None
    folder = suite.ROOT / "scripts/minimax_h3"
    common = ["--model-path", str(checkpoint), "--local-files-only", "--custom-blocks", str(blocks),
              *reference_options, "--prompt", prompt, "--width", str(WIDTH), "--height", str(HEIGHT),
              "--num-frames", str(FRAMES), "--steps", str(GRID_POINTS), "--seed", str(SEED), "--memory-monitor", "rss",
              "--save-metrics", "--show-denoise-steps"]
    ddo = ["--ddo-profile", "auto", "--ddo-vmm-source-cache-gb", SOURCE_CACHE_GB,
           "--ddo-vmm-source-registered-gb", SOURCE_CACHE_GB]
    cases = {}
    table_stage_added = table.is_file()
    for name in names:
        leaf = name == "official-leaf"
        sdnq = name in SDNQ_CASES
        runner = folder / ("run_diffusers_leaf.py" if leaf else "run_dynamic_modular_sdnq.py" if sdnq
                           else "run_dynamic_modular_vmm.py")
        command = [sys.executable, "-B", "-u", str(runner), *common]
        if sdnq:
            command += ["--sdnq-model-path", str(sdnq_checkpoint)]
        elif not leaf:
            command += ddo
            if not reference:
                command += ["--workflow", "t2va"]  # explicit; the reference family passes ref2va in `common`
        features = name in FEATURE_CASES or name in ATTENTION_CASES or sdnq or name in REFERENCE_CASES
        chunk = REFERENCE_CHUNK_ROWS.get(name, CHUNK_ROWS)
        if features:
            options = _set_value(_set_value(EXACT_OPTIONS, "--feed-forward-chunk-size", chunk),
                                 "--normalization-chunk-size", chunk)
            command += [*options, "--adaln-table", str(table)]
        fast = name.startswith("fast-recipe") or name == "sdnq-int8-fast"
        if fast:
            command += _set_value(ATTENTION_OPTIONS, "--transformer-attention",
                                  ATTENTION_BY_CASE.get(name, "flash-attn2"))
        if name in INT8_CASES:
            command += ["--int8-transformer", int8_source]
        stages = []
        if features and not table_stage_added:
            table_command = _set_value(_set_value(command, "--width", str(TABLE_SIZE[0])),
                                       "--height", str(TABLE_SIZE[1]))
            stages.append({"name": "adaln-table", "command": table_command + (list(CACHE_OPTIONS) if fast else [])})
            table_stage_added = True
        profile = sdnq_profile(name) if sdnq else None
        if profile:
            # A profile stage runs two forwards and refuses the block step cache; the attention kernel stays.
            stages += [{"name": "profile-1", "command": command + ["--ddo-profile", profile, "--build-ddo-profile"]},
                       {"name": "profile-2", "command": command + ["--ddo-profile", profile,
                                                                   "--validate-ddo-profile"]}]
            command = command + ["--ddo-profile", profile]
        stages.append({"name": "measure", "command": command + (list(CACHE_OPTIONS) if fast else [])})
        cases[name] = {
            "recipe": RECIPE, "preset": None if leaf else "one_shot_fast" if sdnq else "auto", "profile": profile,
            "dispatcher": None, "hold": None, "stages": stages, "adaln_table": str(table) if features else None,
            "int8_checkpoint": int8_source if name in INT8_CASES else None,
            "sdnq_checkpoint": str(sdnq_checkpoint) if sdnq else None,
            "workflow": "ref2va" if reference else "t2va", "prompt": prompt, "references": references,
            "chunk_rows": int(chunk) if features else 0,
            "routes": {"transformer": "official_diffusers_leaf" if leaf else "sdnq_runtime" if sdnq
                       else "vmm_fast_runtime",
                       "encoder": "diffusers_leaf" if leaf or sdnq else "native_vmm",
                       "vae": "resident_decoder" if features else "diffusers_leaf"},
        }
        if name == "vmm-fast" and "official-leaf" in cases:
            cases[name]["mp4_reference_case"] = "official-leaf"
    return {"schema": 1, "platform": args.platform, "recipe": RECIPE, "family": args.family,
            "nominal_vram_gib": 8, "checkpoint": str(checkpoint), "checkpoint_revision": SNAPSHOT,
            "custom_blocks": str(blocks), "blocks_revision": BLOCKS_REVISION, "cases": cases,
            **({"sdnq_checkpoint": str(sdnq_checkpoint), "sdnq_revision": SDNQ_REVISION} if precision else {}),
            "environment_overrides": {"HF_HUB_OFFLINE": "1", "PYTHONNOUSERSITE": "1",
                                      "PYTORCH_ALLOC_CONF": "expandable_segments:True"}}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _option(command, flag, default=None):
    return command[command.index(flag) + 1] if flag in command else default


def verify_stage(suite, case, stage, output, profile_dir):
    """Accept a stage only when its report shows the planned workload, route and a clean, complete run."""
    path = suite.metrics_file(output)
    report = suite.read_json(path)
    command = next(row["command"] for row in case["stages"] if row["name"] == stage)
    leaf = case["routes"]["transformer"] == "official_diffusers_leaf"
    sdnq = case["routes"]["transformer"] == "sdnq_runtime"
    calibration = stage.startswith("profile-")
    features = case["adaln_table"] is not None
    width, height = int(_option(command, "--width")), int(_option(command, "--height"))
    if report.get("status") != "completed" or report.get("memory_monitor", {}).get("ram_metric") != "rss":
        raise ValueError("Incomplete run or unexpected memory monitor.")
    workload = report.get("workload", {})
    expected = {"prompt": case["prompt"], "width_actual": width, "height_actual": height, "num_frames_actual": FRAMES,
                "steps_requested": GRID_POINTS, "seed": SEED, "dtype": "bfloat16"}
    if case["workflow"] == "ref2va":
        expected.update(task="reference2video_audio", references=case["references"])
    if any(workload.get(key) != value for key, value in expected.items()):
        raise ValueError("The MiniMax-H3 workload differs from the recipe.")
    # The VMM runner serves both workflows and reports which one ran; the Leaf and SDNQ runners are t2va only.
    if case["routes"]["transformer"] == "vmm_fast_runtime":
        partition = "transformer_ref" if case["workflow"] == "ref2va" else "transformer"
        if report.get("workflow") != case["workflow"] or report.get("transformer_subfolder") != partition:
            raise ValueError(f"Expected the {case['workflow']} workflow on the {partition} partition.")
    controls = report.get("requested_controls", {})
    flags = {"text_encoder_read_layers_only": features, "adaln_free_transformer": features,
             "vae_resident_decoder": features, "vae_offload_decoded_chunks": features,
             "rotary_without_concat": features,
             "feed_forward_chunk_size": case["chunk_rows"],
             "normalization_chunk_size": case["chunk_rows"],
             "vae_denormalize_frames": 8 if features else None}
    if any(controls.get(key) != value for key, value in flags.items()):
        raise ValueError("The model options differ from the case.")
    callbacks = report.get("denoise_callbacks", [])
    forwards = (SDNQ_PROFILE_GRID_POINTS - 1) if calibration else FORWARDS
    if len(callbacks) != forwards or not all(_finite(row.get("callback_interval_sec")) for row in callbacks):
        raise ValueError("Expected one timed callback per transformer forward.")
    links = report.get("nvidia_pcie_links") or []
    if not links or any(link.get("reduced_width") is not False for link in links):
        raise ValueError("The GPU link was not at its full PCIe width; reboot and run again.")
    if any(value is True for value in suite.walk_field(report.get("standby_purges", {}), "purged")):
        raise ValueError("Unexpected standby purge.")
    if leaf:
        if report.get("transformer_class") != "MiniMaxH3Transformer3DModel" or report.get("vae_decode_route") != "diffusers_leaf":
            raise ValueError("The Leaf control must run the unmodified transformer and the Leaf VAE.")
    elif sdnq:
        transformer = report.get("dynamic_offload_reports", {}).get("transformer", {})
        recipe = report.get("quantization_recipe") or {}
        if (report.get("runtime") != "sdnq_runtime" or transformer.get("route") != "dynamic_offload"
                or transformer.get("configuration", {}).get("dynamic_offload_execution_mode") != "sdnq_runtime"):
            raise ValueError("The packed SDNQ runtime was not observed.")
        if (recipe.get("quant_method") != "sdnq" or recipe.get("weights_dtype") != "int8"
                or not (report.get("quantized_backend") or {}).get("sdnq_module_count")
                or controls.get("sdnq_model_path") != case["sdnq_checkpoint"]):
            raise ValueError("Expected the saved SDNQ INT8 transformer.")
        suite_sdnq().verify_profile(suite, case, stage, report, profile_dir)
    else:
        vmm = report.get("dynamic_offload_reports", {}).get("transformer", {}).get("runtime", {}).get("vmm", {})
        if any(vmm.get(key) != 0 for key in CLEAN_COUNTERS):
            raise ValueError("The transformer report shows a fault, plan mismatch or transport failure.")
    attention = controls.get("transformer_attention")
    fast = "--block-cache-spans" in command
    expected_attention = _option(command, "--transformer-attention", "default")
    if not leaf and attention != expected_attention:
        raise ValueError("Unexpected transformer attention.")
    if expected_attention != "default":
        applied = report.get("transformer_attention") or {}
        if applied.get("requested") != expected_attention or applied.get("applied") is not True:
            raise ValueError(f"The {expected_attention} attention kernel was not applied.")
    if fast:
        cache = report.get("block_cache") or {}
        if cache.get("skipped_block_calls") != 112 or cache.get("missing_delta") != []:
            raise ValueError("The block step cache did not skip the planned calls.")
    if case["int8_checkpoint"]:
        quantization = report.get("int8_quantization") or {}
        if controls.get("int8_transformer") != case["int8_checkpoint"] or quantization.get("group_size") != 128:
            raise ValueError("Expected the group-128 INT8 transformer.")
    elif not leaf and controls.get("int8_transformer") is not None:
        raise ValueError("Unexpected INT8 transformer.")
    if features:
        # A profile stage runs a short schedule and computes its own tables without saving them.
        action = (report.get("adaln_precompute") or {}).get("action")
        if action != ("computed_and_saved" if stage == "adaln-table" else "computed" if calibration else "loaded"):
            raise ValueError(f"Unexpected AdaLN table action: {action}")
        if not calibration and not Path(case["adaln_table"]).is_file():
            raise ValueError("The saved AdaLN table is missing.")
    if calibration:
        if list(output.glob("*.mp4")) or "decode_video" in {row.get("name") for row in report.get("steps", [])}:
            raise ValueError("A profile stage unexpectedly decoded video.")
        return {str(path): suite.digest(path)}
    phases = {row.get("name") for row in report.get("steps", [])}
    if not {"encode", "denoise", "decode_video", "decode_audio", "save_video"} <= phases:
        raise ValueError("Incomplete phase metrics.")
    for key in ("total_elapsed_sec", "global_peak_vram_absolute_gb", "global_peak_ram_gb"):
        if not _finite(report.get(key)):
            raise ValueError(f"Missing metric: {key}")
    videos = list(output.glob("*.mp4"))
    if len(videos) != 1:
        raise ValueError("Expected one MP4.")
    probe = json.loads(subprocess.check_output(
        [case["ffprobe"], "-v", "error", "-show_entries", "stream=codec_type,width,height,nb_frames", "-of", "json",
         str(videos[0])], text=True, timeout=30))
    streams = probe.get("streams", [])
    visual = [row for row in streams if row.get("codec_type") == "video"]
    if (len(visual) != 1 or (visual[0].get("width"), visual[0].get("height"), str(visual[0].get("nb_frames")))
            != (width, height, str(FRAMES)) or not any(row.get("codec_type") == "audio" for row in streams)):
        raise ValueError("MP4 dimensions, frame count or audio stream differs.")
    return {str(p): suite.digest(p) for p in (path, videos[0])}


def resolve_ffprobe(ffmpeg_bin):
    search = os.pathsep.join(filter(None, (str(ffmpeg_bin or ""), os.environ.get("PATH", ""))))
    tool = shutil.which("ffprobe", path=search)
    if not tool:
        raise ValueError("Install FFmpeg with ffprobe or pass --ffmpeg-bin.")
    return str(Path(tool).resolve())


def main(suite, run):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--platform", choices=("windows", "linux"), default="windows")
    parser.add_argument("--recipe", choices=(RECIPE,), required=True)
    parser.add_argument("--family", choices=tuple(FAMILIES), required=True)
    parser.add_argument("--case", choices=RUNTIME_CASES + FEATURE_CASES + ATTENTION_CASES + SDNQ_CASES + REFERENCE_CASES)
    parser.add_argument("--reference-image", type=Path, help="reference family: your image reference (<Picture 1>).")
    parser.add_argument("--reference-audio", type=Path, help="reference family: your audio reference (<Audio 1>).")
    parser.add_argument("--reference-prompt-file", type=Path,
                        help="reference family: UTF-8 file with the prompt in MiniMax-H3's full-reference format, "
                             "citing <Picture 1> and <Audio 1>.")
    parser.add_argument("--checkpoint", type=Path, help=suite.CHECKPOINT_HELP)
    parser.add_argument("--custom-blocks", type=Path)
    parser.add_argument("--int8-checkpoint", type=Path,
                        help="INT8 transformer of the INT8 cases: a Hub repository with the converted layout "
                             "(default: elismasilva/minimax_h3_int8_convrot256_g128; only the family's partition is "
                             "downloaded) or a root folder converted with scripts/minimax_h3/convert_int8_transformer.py.")
    parser.add_argument("--sdnq-model-path", type=Path,
                        help=f"Local {SDNQ_MODEL} snapshot (precision family). By default the pinned revision is "
                             "used from the Hugging Face cache; only its transformer is fetched when missing.")
    parser.add_argument("--adaln-table", type=Path,
                        help="Saved AdaLN table for the feature or SDNQ cases. Default: adaln_tables/ under the "
                             "recipe's output folder; computed by an extra 864x480 stage when missing.")
    parser.add_argument("--ffmpeg-bin", type=Path)
    parser.add_argument("--output-root", type=Path, default=suite.OUTPUT)
    parser.add_argument("--session-action", choices=("continue", "restart"))
    parser.add_argument("--expected-dll-sha256",
                        help="Optional native library SHA-256 to require; defaults to the installed wheel record.")
    parser.add_argument("--list-cases", action="store_true")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        plan = build_plan(suite, args)
    except ValueError as error:
        parser.error(str(error))
    if args.list_cases:
        if args.preflight or args.execute:
            parser.error("--list-cases cannot be used with --execute or --preflight.")
        suite.print_cases((name, DESCRIPTIONS[name]) for name in plan["cases"])
        return
    if not (args.preflight or args.execute):
        print(json.dumps(plan, indent=2))
        return
    if (args.platform == "windows") != (sys.platform == "win32"):
        parser.error(f"Run the {args.platform} recipe on {args.platform}.")
    resolve_int8_source(plan, args.family)
    plan["ffprobe"] = resolve_ffprobe(args.ffmpeg_bin)
    for case in plan["cases"].values():
        case["ffprobe"] = plan["ffprobe"]
    identity = suite.execution_identity(
        plan, args.expected_dll_sha256.lower() if args.expected_dll_sha256 else None)
    int8 = {case["int8_checkpoint"] for case in plan["cases"].values() if case["int8_checkpoint"]}
    if int8:
        record = int8_record(next(iter(int8)), args.family)
        if not record.is_file() or suite.read_json(record).get("group_size") != 128:
            parser.error("The INT8 checkpoint is not a group-128 conversion.")
        identity["int8_quantization_sha256"] = suite.digest(record)
        identity["packages"]["triton"] = metadata.version("triton-windows" if args.platform == "windows" else "triton")
    kernels = {ATTENTION_BY_CASE.get(name) for name in plan["cases"]}
    if "sage" in kernels:
        identity["packages"]["sageattention"] = metadata.version("sageattention")
    if "sol-attn" in kernels:
        identity["packages"]["triton"] = metadata.version("triton-windows" if args.platform == "windows" else "triton")
    if "sdnq_checkpoint" in plan:
        # The repository also holds a text encoder, VAEs and a second transformer; only the transformer is used.
        suite.ensure_hub_snapshot(plan["sdnq_checkpoint"], "transformer/config.json",
                                  allow_patterns=["transformer/*", "*.json"])
        transformer = Path(plan["sdnq_checkpoint"]) / "transformer"
        if not (transformer / "config.json").is_file() or not any(transformer.glob("*.safetensors")):
            parser.error("Expected the saved SDNQ transformer files.")
        identity["packages"]["sdnq"] = metadata.version("sdnq")
        identity["sdnq_config_sha256"] = suite.digest(transformer / "config.json")
    if args.preflight:
        print(json.dumps(identity, indent=2))
        return
    suite.run_session(parser, args, identity, run, verify=lambda *stage: verify_stage(suite, *stage))
