"""Staged MiniMax-H3 video+audio runner (`t2va`, or `ref2va` with `--workflow`) with the native DDO VMM Fast runtime.

`--workflow ref2va` generates from reference images and audio (`--reference-image`, `--reference-audio`) on the
`transformer_ref` partition: the references are normalized, labelled in the text encoding, encoded by the VAE encoders
in their own phase and packed as clean blocks in front of the generated rows; everything else below is shared.

The workflow comes from the local MiniMax-H3 custom blocks, staged like the
official-Leaf control (`run_diffusers_leaf.py`) and in the phase order of the
LTX video VMM runner: text encoding, preparation, denoising, video decoding and
audio decoding, each component loaded, attached, run and released in its own
phase. The text encoder and the transformer are loaded with DDO's weight-aware
loader, which associates their checkpoint slices, and run on `vmm_fast_runtime`
with native ownership; the text encoder under its own encoder-only ceiling
(`--no-text-encoder-native-vmm` selects official Diffusers leaf offload). The
video VAE is stored in float32 and runs in bfloat16, so it cannot take native
ownership (native slices must match the compute dtype); it uses the same
official routes as the Leaf control: streamed or non-streamed Leaf, or a
resident decoder. The audio VAE is small and resident.

The model optimizations are the same opt-in custom-block features as in the
Leaf control, so a run without them measures DDO alone and a run with them
measures both. `--ddo-profile NAME` (or `auto`) selects a VMM residency profile
for the transformer; `--build-ddo-profile` measures it with a short denoise and
stops before decoding. `--transformer-attention` selects the transformer's
attention kernel (`scripts/helpers/transformer_attention.py`): cuDNN and
FlashAttention 2 through the Diffusers backend API, Sol-Attn through the custom
blocks' dispatch override; `--trace-attention-operators` counts the attention
operators that actually ran (an operator-check run, not a timed one). A
non-default kernel gets its own VMM profile name. The allocator bootstrap runs
before any CUDA-owning import.
"""

import argparse
import contextlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.helpers.pytorch_allocator import configure_pytorch_allocator

configure_pytorch_allocator()

# Allocator bootstrap remains before Torch, DDO or CUDA-owning imports.
from ddo_vmm_bootstrap import ensure_vmm_fast_process, vmm_fast_requested

if not any(flag in sys.argv[1:] for flag in ("--help", "-h")) and vmm_fast_requested(default_backend="vmm"):
    ensure_vmm_fast_process()


from scripts.helpers.runner_logging import configure_runner_logging, quiet_qwen_processor_doc_notices

configure_runner_logging()

from scripts.helpers.transformer_attention import add_transformer_attention_argument, transformer_attention
from scripts.helpers.runner_controls import apply_execution_backing_reclaim, parse_common_arguments
from scripts.helpers.text_encoder_route import (add_text_encoder_arguments, native_text_encoder_config,
                                                resolve_text_encoder_route)
from scripts.helpers.vmm_profile import BUILD_STEPS as VMM_PROFILE_BUILD_STEPS
from scripts.helpers.vmm_profile import add_vmm_profile_arguments, resolve_vmm_profile, workload_profile_name

MODEL_PATH = "MiniMaxAI/MiniMax-H3"
# Options that change what the transformer holds on the device (VMM profile name digest): the AdaLN-free class
# never owns the 13 B projection parameters, and precomputed tables live on the device.
MINIMAX_TRANSFORMER_OPTIONS = ("adaln_free_transformer", "precompute_adaln")
WORKFLOWS = ("t2va", "ref2va")


def transformer_offload_config(config):
    """Use the transport selected by DDO for this runtime."""
    return config


def parse_args(argv=None):
    from diffusers_dynamic_offloader import add_dynamic_offload_arguments

    from scripts.helpers.minimax_h3_custom_blocks import add_custom_blocks_arguments
    from scripts.helpers.runner_reporting import add_reporting_arguments
    from scripts.minimax_h3.run_diffusers_leaf import RECIPE_PROMPT, RECIPE_SEED

    parser = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    add_dynamic_offload_arguments(parser)
    parser.set_defaults(ddo_backend="vmm")
    add_reporting_arguments(parser)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--workflow", choices=WORKFLOWS, default="t2va",
                        help="t2va: text to video with audio, on the `transformer` partition (default). ref2va: "
                             "generation guided by reference images and audio, on the `transformer_ref` partition.")
    parser.add_argument("--reference-image", type=Path, action="append", default=[], metavar="PATH",
                        help="ref2va: an image reference; repeat it for several. They are labelled <Picture 1>, "
                             "<Picture 2>, ... in the given order, which the prompt cites.")
    parser.add_argument("--reference-audio", type=Path, action="append", default=[], metavar="PATH",
                        help="ref2va: an audio reference (voice or music), labelled <Audio 1>, ... after the images; "
                             "it is truncated to the generated duration. Needs at least one image reference.")
    parser.add_argument("--prompt",
                        help="The prompt, encoded verbatim. Default for t2va: the dominoes recipe prompt. ref2va needs "
                             "an explicit prompt in MiniMax-H3's full-reference format (subject_definitions, summary, "
                             "retention_analysis, detailed_description, overall_soundscape, non_diegetic_music) that "
                             "cites the reference labels.")
    parser.add_argument("--width", type=int, default=864)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--num-frames", type=int, default=124,
                        help="Frames at 24 fps; snapped up to 17 * n + 5 and limited to 5-15 s by the blocks.")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=RECIPE_SEED)
    parser.add_argument("--local-files-only", action="store_true")
    add_custom_blocks_arguments(parser)
    # Model optimizations: the same opt-in custom-block features as the Leaf control.
    parser.add_argument("--text-encoder-read-layers-only", action="store_true",
                        help="Load the text encoder with MiniMaxH3TextEncoder: only the 51 layers hidden_states[50] "
                             "needs (exact).")
    parser.add_argument("--precompute-adaln", action="store_true",
                        help="Let the AdaLN preparation step precompute the tables and release the projections of "
                             "the original transformer class (exact; refs huggingface/diffusers#15302).")
    parser.add_argument("--adaln-free-transformer", action="store_true",
                        help="Load the original checkpoint with MiniMaxH3SplitAdaLNTransformer3DModel, which never "
                             "reads the AdaLN projections (exact).")
    parser.add_argument("--adaln-table", type=Path,
                        help="Saved AdaLN tables for the preparation step: loaded when they match, otherwise "
                             "computed and saved here. Implies --precompute-adaln for the original class.")
    parser.add_argument("--vae-stream", action="store_true", help="Streamed official Leaf for the video VAE.")
    parser.add_argument("--vae-resident-decoder", action="store_true",
                        help="Keep the video VAE decoder and post_quant_conv on the GPU; the unused encoder stays "
                             "on the CPU.")
    parser.add_argument("--vae-offload-decoded-chunks", action="store_true",
                        help="Keep the latents and finished temporal decode chunks in host memory (exact; refs "
                             "huggingface/diffusers#15119).")
    parser.add_argument("--vae-denormalize-frames", type=int, metavar="FRAMES",
                        help="Revert the decoded pixel normalization FRAMES frames at a time instead of as one "
                             "whole-clip float32 pass (exact; the custom blocks suggest 8; refs "
                             "huggingface/diffusers#15119).")
    parser.add_argument("--feed-forward-chunk-size", type=int, default=0, metavar="ROWS",
                        help="Run each transformer block's feed-forward half over ROWS packed rows at a time to "
                             "bound its activation memory; 0 (default) keeps the whole-sequence pass.")
    parser.add_argument("--normalization-chunk-size", type=int, default=0, metavar="ROWS",
                        help="Run each transformer block's RMS norm and AdaLN modulation over ROWS packed rows at a "
                             "time (exact); 0 (default) keeps the whole-sequence pass.")
    parser.add_argument("--inplace-residuals", action="store_true",
                        help="Add each transformer block's gated residuals into its input during inference instead "
                             "of new sequence-sized tensors (exact; off by default).")
    parser.add_argument("--rotary-without-concat", action="store_true",
                        help="Apply RoPE into one output instead of assembling it with torch.cat (exact; refs "
                             "huggingface/diffusers#15401; off by default).")
    parser.add_argument("--block-cache-spans", metavar="SPANS",
                        help="Approximate step cache (local block_cache module): transformer block spans such as "
                             "'7-11,13' whose update is reused on --block-cache-reuse-forwards (changes the output).")
    parser.add_argument("--block-cache-reuse-forwards", metavar="FORWARDS",
                        help="Zero-based transformer forwards that reuse the span updates, such as '6,8,10-12'.")
    parser.add_argument("--block-cache-delta-dtype", choices=("float32", "same"), default="float32",
                        help="Storage dtype of the reused span updates (default float32).")
    parser.add_argument("--int8-transformer", type=Path, metavar="ROOT",
                        help="Load the transformer from ROOT/transformer, an INT8 W8A8 ConvRot checkpoint converted "
                             "locally with scripts/minimax_h3/convert_int8_transformer.py; the local int8_quant "
                             "module builds the six block linears as INT8 layers (needs --adaln-free-transformer "
                             "and --adaln-table; a group-128 checkpoint runs on the module's Triton kernels, a "
                             "per-channel checkpoint on comfy-kitchen). Approximate: changes the output.")
    parser.add_argument("--int8-simulation", choices=("rowwise", "convrot256", "convrot256_g128"),
                        help="Quality check of INT8 W8A8 (local int8_simulation module): the six linears of every "
                             "transformer block compute with per-row INT8 activations and per-channel INT8 weights, "
                             "simulated with integer-valued bfloat16 GEMMs; convrot256 first rotates activations and "
                             "weights by a group-256 Hadamard matrix; convrot256_g128 uses the regular Hadamard and one "
                             "scale per 128 input columns on both sides (dequantized TF32 products). Changes the "
                             "output; the time is not an INT8 time.")
    parser.add_argument("--int8-simulation-stats", type=int, metavar="N",
                        help="With --int8-simulation: also compute the exact bfloat16 product on every N-th row chunk "
                             "and record each linear's relative error per forward (slower).")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/minimax_h3_vmm")
    add_transformer_attention_argument(parser)
    add_text_encoder_arguments(parser)
    add_vmm_profile_arguments(parser)
    args = parse_common_arguments(parser, argv, canonical_native=True, workload_profiles=True,
                                  canonical_video=True, purge_phases=("before_run", "before_transformer",
                                                                      "after_run"))
    if args.ddo_backend != "vmm" or args.ddo_preset != "auto":
        parser.error("This runner runs native VMM Fast only: --ddo-backend vmm --ddo-preset auto")
    resolve_text_encoder_route(parser, args, native_default=True)
    if args.workflow == "t2va":
        if args.reference_image or args.reference_audio:
            parser.error("--reference-image and --reference-audio need --workflow ref2va.")
        if args.prompt is None:
            args.prompt = RECIPE_PROMPT
    else:
        if not args.reference_image:
            parser.error("--workflow ref2va needs at least one --reference-image (audio cannot be the only reference).")
        if len(args.reference_image) > 9 or len(args.reference_audio) > 3:
            parser.error("ref2va accepts at most 9 image and 3 audio references.")
        missing = [str(path) for path in (*args.reference_image, *args.reference_audio) if not path.is_file()]
        if missing:
            parser.error(f"Reference files not found: {', '.join(missing)}")
        if not args.prompt:
            parser.error("--workflow ref2va needs an explicit --prompt that cites the reference labels.")
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.width % 32 or args.height % 32:
        parser.error("--width and --height must be multiples of 32")
    if args.adaln_table is not None and not args.adaln_free_transformer:
        args.precompute_adaln = True
    if args.feed_forward_chunk_size < 0:
        parser.error("--feed-forward-chunk-size must be nonnegative (0 disables chunking).")
    if args.normalization_chunk_size < 0:
        parser.error("--normalization-chunk-size must be nonnegative (0 disables chunking).")
    if args.vae_denormalize_frames is not None and args.vae_denormalize_frames < 1:
        parser.error("--vae-denormalize-frames must be a positive frame count.")
    if (args.block_cache_spans is None) != (args.block_cache_reuse_forwards is None):
        parser.error("--block-cache-spans and --block-cache-reuse-forwards must be given together.")
    if args.block_cache_spans is not None:
        if args.inplace_residuals:
            parser.error("--block-cache-spans keeps block inputs, which --inplace-residuals overwrites.")
        if args.build_ddo_profile:
            parser.error("A VMM profile build runs a short schedule; build it without --block-cache-spans.")
        from block_cache import BlockCachePolicy, parse_index_list, parse_spans
        try:
            args.block_cache_policy = BlockCachePolicy(
                spans=parse_spans(args.block_cache_spans),
                reuse_forwards=parse_index_list(args.block_cache_reuse_forwards),
                delta_dtype=args.block_cache_delta_dtype).to_dict()  # plain data for the recorded controls
        except ValueError as error:
            parser.error(str(error))
    else:
        args.block_cache_policy = None
    if args.int8_simulation and args.build_ddo_profile:
        parser.error("A VMM profile build times the normal forward; build it without --int8-simulation.")
    if args.int8_simulation_stats is not None and (not args.int8_simulation or args.int8_simulation_stats < 1):
        parser.error("--int8-simulation-stats needs --int8-simulation and a positive chunk interval.")
    if args.int8_transformer is not None:
        if not args.adaln_free_transformer or args.adaln_table is None:
            parser.error("--int8-transformer needs --adaln-free-transformer and --adaln-table (it has no AdaLN "
                         "projections; a missing table is computed from the original checkpoint).")
        if args.int8_simulation:
            parser.error("--int8-transformer already computes in INT8; it cannot be combined with --int8-simulation.")
        subfolder = transformer_subfolder(args.workflow)
        if not (args.int8_transformer / subfolder / "int8_quantization.json").is_file():
            parser.error(f"{args.int8_transformer} has no {subfolder}/int8_quantization.json; convert it first "
                         f"(convert_int8_transformer.py --subfolder {subfolder}).")
    if args.vae_resident_decoder and args.vae_stream:
        parser.error("--vae-resident-decoder replaces the VAE Leaf; it cannot be combined with --vae-stream.")
    # A ref2va profile is kept apart: another partition and a longer packed sequence (the reference blocks).
    workload = f"{args.width}x{args.height}x{args.num_frames}"
    resolve_vmm_profile(parser, args, workload_profile_name(
        "minimax-h3", workload if args.workflow == "t2va" else f"ref2va-{workload}", args,
        transformer_profile_options(args)))
    return args


def transformer_subfolder(workflow):
    """Checkpoint partition of a workflow: `transformer` for t2va, `transformer_ref` (its own weights) for ref2va."""
    return "transformer_ref" if workflow == "ref2va" else "transformer"


def transformer_profile_options(args):
    """Options in the VMM profile name digest. A non-default attention kernel changes the forward time and feed-forward
    or normalization chunking and in-place residuals change the activation peak, so each gets its own profile, while the defaults keep the digest (and the
    saved profiles) of runs before the options existed."""
    options = MINIMAX_TRANSFORMER_OPTIONS
    if args.transformer_attention != "default":
        options += ("transformer_attention",)
    if args.feed_forward_chunk_size:
        options += ("feed_forward_chunk_size",)
    if args.normalization_chunk_size:
        options += ("normalization_chunk_size",)
    if args.inplace_residuals:
        options += ("inplace_residuals",)
    if args.rotary_without_concat:
        options += ("rotary_without_concat",)
    if args.int8_simulation:
        options += ("int8_simulation",)
    if args.int8_transformer is not None:
        options += ("int8_transformer",)
    return options


INT8_SIMULATION_LINEARS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")


def int8_simulation_targets(transformer):
    """Weights of the six linears of every main transformer block (300 for MiniMax-H3), by name
    (`transformer_blocks.<i>.<linear>`); the token refiner, embeddings, text projection and output heads stay
    bfloat16."""
    import torch  # after the allocator bootstrap, like main()

    targets = {}
    for index, block in enumerate(transformer.transformer_blocks):
        modules = dict(block.named_modules())
        for name in INT8_SIMULATION_LINEARS:
            module = modules.get(name)
            if not isinstance(module, torch.nn.Linear):
                raise RuntimeError(f"Transformer block has no linear {name!r} for --int8-simulation")
            targets[f"transformer_blocks.{index}.{name}"] = module.weight
    return targets


def profile_build_grid_points():
    """Grid points of a profile build: `VMM_PROFILE_BUILD_STEPS` forwards.

    MiniMax-H3 counts `num_inference_steps` as sigma grid points, one more than the forwards, while DDO needs
    `VMM_PROFILE_BUILD_STEPS` (3) forwards to time two steady steps and compare the floor with the ceiling. With
    only 3 grid points (2 forwards) the first build finalizes at the floor without measuring the ceiling. A build
    therefore uses its own fixed short schedule, whatever `--steps` says.
    """
    return VMM_PROFILE_BUILD_STEPS + 1


def main(argv=None, transformer_observer=None):
    """Run the staged workflow; `transformer_observer` is for explicit diagnostic entries only (no CLI flag).

    An observer is attached to the transformer after DDO and detached after the denoise; it must only read tensors.
    Its `report()` is stored under `metrics["block_influence"]`.
    """
    args = parse_args(argv)
    import diffusers
    import psutil
    import torch
    from diffusers.hooks.group_offloading import apply_group_offloading
    from diffusers.modular_pipelines import SequentialPipelineBlocks
    from diffusers.utils.export_utils import encode_video
    from diffusers_dynamic_offloader import (
        enable_offload,
        from_pretrained_with_dynamic_offload,
        remove_dynamic_offload,
        resolve_dynamic_offload_backend,
    )
    from huggingface_hub import snapshot_download
    from transformers import Qwen2Tokenizer, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    from scripts.helpers.inference_utils import flush
    from scripts.helpers.minimax_h3_custom_blocks import load_custom_blocks
    from scripts.helpers.modular_execution_device import pin_execution_device
    from scripts.helpers.modular_progress import observe_denoise_steps
    from scripts.helpers.runner_reporting import RunnerReporting
    from scripts.helpers.transformers_sdpa import expanded_key_value_heads
    from scripts.helpers.windows_memory_lists import windows_memory_lists
    from scripts.minimax_h3.run_diffusers_leaf import PREPARATION_DEFAULTS

    custom, custom_blocks_metadata = load_custom_blocks(args)
    model = args.model_path
    loading = {"local_files_only": args.local_files_only}
    device, dtype = "cuda:0", torch.bfloat16
    route = resolve_dynamic_offload_backend(args.ddo_backend, args.ddo_preset)
    config = apply_execution_backing_reclaim(route.build_config_from_args(args), args)
    encoder_config = (native_text_encoder_config(config, args.text_encoder_vmm_resident_weight_budget_gb)
                      if args.text_encoder_native_vmm else None)
    transformer_ddo_config = transformer_offload_config(config)
    if args.int8_transformer is not None:
        from dataclasses import replace

        # Preserve the INT8 payload/backend forward and use its own native floor.
        transformer_ddo_config = replace(config, vmm_native_transport=True, vmm_module_pattern=".*", vmm_float8_weight_only=False, profile_name=None, build_profile=False)
    vae_leaf = {"offload_type": "leaf_level", "use_stream": True, "record_stream": False,
                "low_cpu_mem_usage": True, "non_blocking": False}
    ref2va = args.workflow == "ref2va"
    subfolder = transformer_subfolder(args.workflow)

    def stage(*blocks):
        """One sub-pipeline over local blocks, pinned to the execution device."""
        composite = (SequentialPipelineBlocks.from_blocks_dict({type(block).__name__: block for block in blocks})
                     if len(blocks) > 1 else blocks[0])
        return pin_execution_device(composite.init_pipeline(), device)

    def snapshot_memory(label):
        """Windows memory lists and this process's RSS at a phase boundary (read-only; None when unavailable)."""
        metrics.setdefault("memory_lists", {})[label] = {
            "lists": windows_memory_lists(), "process_rss_gib": psutil.Process().memory_info().rss / 2**30}

    metrics = {
        "runner": Path(__file__).stem,
        "workflow": args.workflow,
        "transformer_subfolder": subfolder,
        "model": model,
        "custom_blocks": custom_blocks_metadata,
        "backend": route.backend,
        "preset": route.effective_preset,
        "ddo_enabled": True,
        "text_encoder_route_requested": "native" if args.text_encoder_native_vmm else "diffusers_leaf",
        "events": [],
        "steps": [],
        "denoise_callbacks": [],
        "workload": {
            "task": "text2video_audio" if args.workflow == "t2va" else "reference2video_audio",
            "references": ([{"kind": "image", "path": str(path)} for path in args.reference_image]
                           + [{"kind": "audio", "path": str(path)} for path in args.reference_audio]),
            "prompt": args.prompt,
            "width": args.width,
            "height": args.height,
            "num_frames_requested": args.num_frames,
            "steps_requested": args.steps,
            "seed": args.seed,
            "dtype": "bfloat16",
        },
        "model_optimizations": {"text_encoder_read_layers_only": args.text_encoder_read_layers_only,
                                "precompute_adaln": args.precompute_adaln,
                                "adaln_free_transformer": args.adaln_free_transformer,
                                "adaln_table": str(args.adaln_table) if args.adaln_table else None,
                                "vae_offload_decoded_chunks": args.vae_offload_decoded_chunks,
                                "vae_denormalize_frames": args.vae_denormalize_frames,
                                "feed_forward_chunk_size": args.feed_forward_chunk_size,
                                "normalization_chunk_size": args.normalization_chunk_size,
                                "inplace_residuals": args.inplace_residuals,
                                "rotary_without_concat": args.rotary_without_concat,
                                "block_cache_policy": args.block_cache_policy,
                                "int8_simulation": args.int8_simulation,
                                "int8_simulation_stats": args.int8_simulation_stats,
                                "int8_transformer": str(args.int8_transformer) if args.int8_transformer else None},
        "diffusers_source": diffusers.__file__,
    }

    with RunnerReporting(args, metrics, device) as run:
        with run.phase("metadata"):
            vae_config = custom.AutoencoderKLMiniMaxH3.load_config(model, subfolder="vae", **loading)
            audio_config = custom.AutoencoderKLMiniMaxH3Audio.load_config(model, subfolder="audio_vae", **loading)
            transformer_config = custom.MiniMaxH3Transformer3DModel.load_config(model, subfolder=subfolder,
                                                                                **loading)
            observed = {"vae_latent_channels": vae_config.get("latent_channels"),
                        "vae_clip_length": vae_config.get("clip_length"),
                        "audio_sampling_rate": audio_config.get("sampling_rate"),
                        "audio_latent_channels": audio_config.get("latent_channels"),
                        "patch_size": list(transformer_config.get("patch_size") or [])}
            if observed != PREPARATION_DEFAULTS:
                raise ValueError(f"Checkpoint geometry {observed} differs from the preparation defaults "
                                 f"{PREPARATION_DEFAULTS}; preparation would run without the matching components.")
            metrics["checkpoint_geometry"] = observed
            model_root = Path(model)
            if not model_root.is_dir():
                model_root = Path(snapshot_download(model, allow_patterns=["tokenizer/*", "processor/*"], **loading))
            metrics["resolved_model_root"] = str(model_root)
            tokenizer = Qwen2Tokenizer.from_pretrained(model_root / "tokenizer")
            with quiet_qwen_processor_doc_notices():
                processor = Qwen3VLProcessor.from_pretrained(model_root / "processor")

        plan = {}
        if ref2va:
            with run.phase("prepare_references"):
                # Images first, then audio, in the given order: the order labels them <Picture N> / <Audio N> in the
                # presentation the prompt cites. The setup step resolves the plan (canvas, 17 * n + 5 frames) and
                # normalizes every reference onto MiniMax-H3's own rates and resolutions.
                reference_types = sys.modules[custom.MiniMaxH3Reference.__module__]
                references = ([reference_types.MiniMaxH3ImageReference.from_file(path)
                               for path in args.reference_image]
                              + [reference_types.MiniMaxH3AudioReference.from_file(path)
                                 for path in args.reference_audio])
                setup = stage(custom.MiniMaxH3Ref2VASetupStep())
                plan = setup(references=references, height=args.height, width=args.width,
                             num_frames=args.num_frames, output=["height", "width", "num_frames",
                                                                "normalized_references"])
                del setup, references

        with run.phase("load_text_encoder"):
            encoder_class = (custom.MiniMaxH3TextEncoder if args.text_encoder_read_layers_only
                             else Qwen3VLForConditionalGeneration)
            if encoder_config is not None:
                # DDO's weight-aware loader associates checkpoint slices for native ownership.
                encoder_load = from_pretrained_with_dynamic_offload(
                    model, model_loader=encoder_class, subfolder="text_encoder", torch_dtype=dtype,
                    low_cpu_mem_usage=True, dynamic_offload_config=encoder_config, apply_dynamic=False, **loading)
                text_encoder = encoder_load.module.eval()
                run.report(encoder_load.inspect_vmm_component(component="text_encoder"), "text_encoder_preflight")
                del encoder_load
            else:
                text_encoder = encoder_class.from_pretrained(model, subfolder="text_encoder", dtype=dtype,
                                                             **loading).eval()
            metrics["text_encoder_class"] = type(text_encoder).__name__
            metrics["text_encoder_layers"] = len(text_encoder.model.language_model.layers)
        with run.phase("attach_text_encoder"):
            if encoder_config is not None:
                text_result = enable_offload(text_encoder, component="text_encoder", config=encoder_config,
                                             route="dynamic_offload", execution_device=device,
                                             use_environment=False, record_event=run.tracker.record_event)
            else:
                text_result = enable_offload(text_encoder, component="text_encoder",
                                             preset="diffusers_leaf_offload_compat", group_offload=True,
                                             dynamic_offload=False, offload_type="leaf_level",
                                             execution_device=device, use_environment=False,
                                             record_event=run.tracker.record_event)
            prompt_pipe = stage(custom.MiniMaxH3Ref2VATextEncoderStep() if ref2va else custom.MiniMaxH3TextEncoderStep())
            prompt_pipe.update_components(text_encoder=text_result.module, tokenizer=tokenizer, processor=processor)
        with text_result.cleanup_on_error(), run.phase("encode"):
            # ref2va prepends the reference labels and the image tokens to the verbatim prompt. That presentation runs
            # to thousands of tokens, so the conditioner's grouped-query attention expands its key/value heads: with
            # `enable_gqa` PyTorch would take the math kernel and materialize the whole score matrix (16 GiB for one
            # image reference). The t2va prompt is a few hundred tokens and keeps the default path.
            reference_inputs = {"normalized_references": plan["normalized_references"]} if ref2va else {}
            with expanded_key_value_heads() if ref2va else contextlib.nullcontext():
                encoded = prompt_pipe(prompt=args.prompt, **reference_inputs,
                                      output=["prompt_embeds", "text_token_tags"])
            metrics["text_encoder_attention"] = "sdpa_expanded_kv_heads" if ref2va else "sdpa_default"
            # Keep only downstream tensors, on CPU, before releasing the encoder.
            encoded = {key: value.cpu() if isinstance(value, torch.Tensor) else value for key, value in encoded.items()}
            run.report(text_result.metrics_snapshot(), "text_encoder")
        with run.phase("cleanup_text_encoder"):
            remove_dynamic_offload(text_encoder)
            del text_encoder, text_result, tokenizer, processor, prompt_pipe
            flush()

        condition = {}
        if ref2va:
            with run.phase("encode_references"):
                # The video VAE (stored in float32, run in bfloat16 like the decode) encodes the image references and
                # the audio VAE the audio references; both are small next to the transformer, so they stay resident
                # for this phase only. The conditioning latents wait on the CPU until the layout step needs them.
                vae = custom.AutoencoderKLMiniMaxH3.from_pretrained(model, subfolder="vae", torch_dtype=dtype,
                                                                    **loading).eval().to(device)
                audio_vae = custom.AutoencoderKLMiniMaxH3Audio.from_pretrained(model, subfolder="audio_vae",
                                                                               torch_dtype=dtype, **loading).eval()
                audio_vae.to(device)
                encode_references = stage(custom.MiniMaxH3Ref2VAReferenceEncoderStep())
                encode_references.update_components(vae=vae, audio_vae=audio_vae)
                condition = encode_references(normalized_references=plan["normalized_references"],
                                              output=["condition_latents", "audio_condition_latents"])
                condition = {key: [latent.cpu() for latent in value] for key, value in condition.items()}
                del encode_references, vae, audio_vae
                flush()

        with run.phase("purge_before_transformer"):
            run.purge_before_transformer()

        with run.phase("load_transformer"):
            transformer_class = (custom.MiniMaxH3SplitAdaLNTransformer3DModel if args.adaln_free_transformer
                                 else custom.MiniMaxH3Transformer3DModel)
            transformer_source = model
            if args.int8_transformer is not None:
                # A locally converted INT8 checkpoint: same parameter names, INT8 block linears with float32 scales,
                # mapped by DDO like any other tensor. The model class is unchanged: int8_quant builds the listed
                # linears as INT8 layers before the weights load. The AdaLN table comes from the original checkpoint.
                from int8_quant import int8_model_class, read_conversion

                record = read_conversion(args.int8_transformer / subfolder)
                # The checkpoint's scheme selects the kernel: per channel -> comfy-kitchen, group 128 -> own Triton.
                transformer_class = int8_model_class(custom.MiniMaxH3SplitAdaLNTransformer3DModel,
                                                     record["targets"], record["convrot_groupsize"],
                                                     group_size=record["group_size"])
                transformer_source = str(args.int8_transformer)
                metrics["int8_quantization"] = record
            # DDO's weight-aware loader associates checkpoint slices for native ownership; the AdaLN-free class
            # builds no projections, so DDO never owns them.
            loaded = from_pretrained_with_dynamic_offload(
                transformer_source, model_loader=transformer_class, subfolder=subfolder, torch_dtype=dtype,
                low_cpu_mem_usage=True, dynamic_offload_config=transformer_ddo_config, apply_dynamic=False,
                **(loading if args.int8_transformer is None else {"local_files_only": True}))
            transformer = loaded.module.eval()
            run.report(loaded.inspect_vmm_component(component="transformer"), "transformer_preflight")
            del loaded
            metrics["transformer_class"] = type(transformer).__name__
            if args.feed_forward_chunk_size:
                transformer.set_feed_forward_chunk_size(args.feed_forward_chunk_size)
            if args.normalization_chunk_size:
                transformer.set_normalization_chunk_size(args.normalization_chunk_size)
            if args.inplace_residuals:
                transformer.set_inplace_residuals()
            if args.rotary_without_concat:
                transformer.set_rotary_without_concat()
            scheduler = custom.MiniMaxH3Scheduler.from_pretrained(model, subfolder="scheduler", **loading)
            audio_scheduler = custom.MiniMaxH3Scheduler.from_pretrained(model, subfolder="audio_scheduler", **loading)
        with run.phase("prepare"):
            if ref2va:
                # One packed block per reference; the conditioning noise is drawn first, one draw per condition,
                # then the noise of the generated rows, from the same generator.
                prepare = stage(custom.MiniMaxH3Ref2VAPrepareLayoutStep(), custom.MiniMaxH3PrepareConditionLatentsStep(),
                                custom.MiniMaxH3PrepareLatentsStep(), custom.MiniMaxH3Ref2VAPrepareLatentsStep(),
                                custom.MiniMaxH3SetTimestepsStep())
                workflow_inputs = {"normalized_references": plan["normalized_references"], **condition,
                                   "height": plan["height"], "width": plan["width"], "num_frames": plan["num_frames"]}
            else:
                prepare = stage(custom.MiniMaxH3NoKeyframeAnchorsStep(), custom.MiniMaxH3PrepareLayoutStep(),
                                custom.MiniMaxH3PrepareLatentsStep(), custom.MiniMaxH3SetTimestepsStep())
                workflow_inputs = {"height": args.height, "width": args.width, "num_frames": args.num_frames}
            prepare.update_components(scheduler=scheduler, audio_scheduler=audio_scheduler)
            prepared = prepare(
                text_token_tags=encoded["text_token_tags"],
                **workflow_inputs,
                num_inference_steps=profile_build_grid_points() if args.build_ddo_profile else args.steps,
                generator=torch.Generator("cpu").manual_seed(args.seed),
            )
            del prepare, workflow_inputs, condition, plan
            metrics["executed_steps"] = len(prepared.get("timesteps"))
            metrics["workload"].update(height_actual=prepared.get("height"), width_actual=prepared.get("width"),
                                       num_frames_actual=prepared.get("num_frames"),
                                       num_latent_frames=prepared.get("num_latent_frames"),
                                       num_audio_latents=prepared.get("num_audio_latents"))

        if args.precompute_adaln or args.adaln_free_transformer:
            snapshot_memory("before_precompute_adaln")
            with run.phase("precompute_adaln"):
                # The custom blocks' preparation step, before DDO attaches: load matching saved tables or compute
                # them. The DDO loader records no component spec, so the projections are handed over as a
                # streaming reader of the same checkpoint; it only reads them when no table matches. A profile build
                # uses a short schedule, so it never writes over the saved table of the full one.
                if ref2va:
                    prepare_adaln = stage(custom.MiniMaxH3Ref2VAPrepareAdaLNStep())
                    prepare_adaln.update_components(transformer_ref=transformer)
                else:
                    prepare_adaln = stage(custom.MiniMaxH3PrepareAdaLNStep())
                    prepare_adaln.update_components(transformer=transformer)
                projections = (custom.MiniMaxH3AdaLNCheckpointReader.from_pretrained(
                    model, subfolder=subfolder, local_files_only=True) if args.adaln_free_transformer else None)
                table = None if args.build_ddo_profile or args.adaln_table is None else str(args.adaln_table)
                metrics["adaln_precompute"] = prepare_adaln(
                    state=prepared, precompute_adaln=args.precompute_adaln, adaln_table_path=table,
                    adaln_projections=projections, output="adaln_preparation")
                metrics["adaln_precompute"]["forwards"] = len(prepared.get("row_timestep_plan"))
                del prepare_adaln, projections
            snapshot_memory("after_precompute_adaln")

        with run.phase("attach_transformer"):
            result = enable_offload(
                transformer,
                component="transformer",
                config=transformer_ddo_config,
                route="dynamic_offload",
                execution_device=device,
                use_environment=False,
                record_event=run.tracker.record_event,
                # The INT8 component route runs at its structural floor, without a residency profile.
                **({"profile_name": args.ddo_profile, "build_profile": args.build_ddo_profile}
                   if args.ddo_profile and args.int8_transformer is None else {}),
            )
        if transformer_observer is not None:
            transformer_observer.attach(transformer)
        block_cache = None
        if args.block_cache_policy is not None:
            from block_cache import BlockCachePolicy, apply_block_cache

            # Attached after DDO, so the skipped blocks' submodule hooks simply do not run on reuse forwards.
            block_cache = apply_block_cache(transformer, transformer.transformer_blocks,
                                            BlockCachePolicy.from_dict(args.block_cache_policy))
        int8_simulation = None
        if args.int8_simulation:
            from int8_simulation import Int8SimulationMode

            # Selected after DDO attached, by parameter identity; the mode raises if a forward misses one of them.
            int8_simulation = Int8SimulationMode(
                int8_simulation_targets(transformer),
                rotation_group=256 if args.int8_simulation.startswith("convrot256") else 0,
                group_size=128 if args.int8_simulation == "convrot256_g128" else 0,
                stats_every=args.int8_simulation_stats)
            int8_simulation_hook = transformer.register_forward_pre_hook(
                lambda module, args, mode=int8_simulation: mode.begin_forward())
        with result.cleanup_on_error():
            with run.phase("denoise"):
                last_callback = time.perf_counter()
                started = last_callback
                timer = result.execution_timer(enabled=args.ddo_gpu_timing)

                def on_step(execution_timer=timer):
                    nonlocal last_callback
                    execution_timer.mark_step()
                    now = time.perf_counter()
                    elapsed = now - last_callback
                    metrics["denoise_callbacks"].append({"step": len(metrics["denoise_callbacks"]) + 1,
                                                         "callback_interval_sec": elapsed,
                                                         "scope": "asynchronous_host_progress"})
                    last_callback = now
                    if len(metrics["denoise_callbacks"]) == 1:
                        snapshot_memory("after_denoise_step_1")
                    if args.show_denoise_steps:
                        print(f"Step {len(metrics['denoise_callbacks'])}: {elapsed:.3f} s (host progress)",
                              flush=True)

                if ref2va:
                    # The same loop against the `transformer_ref` partition, with the reference rows held clean.
                    denoise = stage(observe_denoise_steps(custom.MiniMaxH3Ref2VADenoiseStep(), on_step))
                    denoise.update_components(transformer_ref=transformer, scheduler=scheduler,
                                              audio_scheduler=audio_scheduler)
                else:
                    denoise = stage(observe_denoise_steps(custom.MiniMaxH3DenoiseStep(), on_step))
                    denoise.update_components(transformer=transformer, scheduler=scheduler,
                                              audio_scheduler=audio_scheduler)
                after_denoise = stage(custom.MiniMaxH3AfterDenoiseStep())
                with transformer_attention(transformer, args.transformer_attention, metrics,
                                           trace_operators=args.trace_attention_operators), timer, \
                        result.profile_run() as profile_report, \
                        (int8_simulation if int8_simulation is not None else contextlib.nullcontext()):
                    # CPU readback of both latents is the completion boundary; no per-step waits.
                    denoised = denoise(state=prepared, prompt_embeds=encoded["prompt_embeds"].to(device))
                    outputs = after_denoise(state=denoised, output=["latents", "audio_latents"])
                    latents, audio_latents = outputs["latents"].cpu(), outputs["audio_latents"].cpu()
                if args.ddo_profile:
                    metrics["ddo_profile"] = profile_report
                metrics["denoise_through_cpu_readback_sec"] = time.perf_counter() - started
                metrics["denoise_progress_complete"] = len(metrics["denoise_callbacks"]) == metrics["executed_steps"]
                metrics["execution_timing"] = timer.snapshot(wait=args.ddo_gpu_timing)
            if transformer_observer is not None:
                metrics["block_influence"] = transformer_observer.report()
                transformer_observer.detach()
            if int8_simulation is not None:
                int8_simulation_hook.remove()
                int8_simulation.finish()
                metrics["int8_simulation"] = int8_simulation.report()
                del int8_simulation
            if block_cache is not None:
                metrics["block_cache"] = block_cache.report()
                block_cache.remove()
                del block_cache
            with run.phase("collect_transformer"):
                run.report(result.metrics_snapshot(collect_completed=True,
                                                   execution_timing=timer if args.ddo_gpu_timing else None),
                           "transformer")
        with run.phase("cleanup_transformer"):
            remove_dynamic_offload(transformer)
            transformer.clear_adaln_modulation()
            del result, transformer, prepared, denoise, after_denoise, denoised, outputs, scheduler, audio_scheduler
            del encoded, timer, on_step
            flush()

        if args.build_ddo_profile:
            # The VMM residency profile is saved; decode would not change it.
            metrics.update(status="completed", operation="vmm_residency_profile_build")
            print(f"VMM residency profile build complete: {metrics.get('ddo_profile')}", flush=True)
            return

        with run.phase("load_vae"):
            # Stored in float32; like the official load_components(dtype=torch.bfloat16), run in bfloat16.
            vae = custom.AutoencoderKLMiniMaxH3.from_pretrained(model, subfolder="vae", torch_dtype=dtype,
                                                                **loading).eval()
        with run.phase("attach_vae"):
            if args.vae_resident_decoder:
                # t2va only decodes: post_quant_conv and the decoder are all `decode` runs.
                vae.post_quant_conv.to(device)
                vae.decoder.to(device)
                metrics["vae_decode_route"] = "resident_decoder"
            else:
                options = vae_leaf if args.vae_stream else {"offload_type": "leaf_level", "use_stream": False}
                apply_group_offloading(vae, onload_device=torch.device(device), offload_device=torch.device("cpu"),
                                       **options)
                metrics["vae_decode_route"] = "diffusers_leaf_stream" if args.vae_stream else "diffusers_leaf"
            if args.vae_offload_decoded_chunks:
                vae.enable_decoded_chunk_offload()
            decode_video = stage(custom.MiniMaxH3VideoDecodeStep())
            decode_video.update_components(vae=vae)
        with run.phase("decode_video"):
            videos = decode_video(latents=latents.to(device), denormalize_frames=args.vae_denormalize_frames,
                                  output="videos")
            del latents
        with run.phase("cleanup_vae"):
            del decode_video, vae
            flush()

        with run.phase("load_audio_vae"):
            audio_vae = custom.AutoencoderKLMiniMaxH3Audio.from_pretrained(model, subfolder="audio_vae",
                                                                           torch_dtype=dtype, **loading).eval()
        with run.phase("attach_audio_vae"):
            audio_vae.to(device)
            metrics["audio_vae_decode_route"] = "resident"
            decode_audio = stage(custom.MiniMaxH3AudioDecodeStep())
            decode_audio.update_components(audio_vae=audio_vae)
        with run.phase("decode_audio"):
            decoded = decode_audio(audio_latents=audio_latents.to(device), output=["audio", "sampling_rate"])
            audio, sampling_rate = decoded["audio"], decoded["sampling_rate"]
            del audio_latents, decoded
        with run.phase("cleanup_audio_vae"):
            del decode_audio, audio_vae
            flush()

        with run.phase("save_video"):
            args.output_dir.mkdir(parents=True, exist_ok=True)
            encode_video(videos[0], fps=24, audio=audio[0], audio_sample_rate=sampling_rate,
                         output_path=str(args.output_dir / "video.mp4"))
            metrics["audio_sampling_rate"] = sampling_rate
            del videos, audio


if __name__ == "__main__":
    main()
