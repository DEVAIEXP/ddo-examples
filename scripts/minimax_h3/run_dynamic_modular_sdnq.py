"""Staged MiniMax-H3 text-to-video+audio (`t2va`) runner for a saved SDNQ transformer on DDO's `sdnq_runtime`.

The comparison control for third-party SDNQ checkpoints such as `OzzyGT/MiniMax_H3_sdnq_dynamic_8bit`. The
workflow, phases and metrics are those of `run_dynamic_modular_vmm.py`; only the transformer changes: it is loaded
from the SDNQ checkpoint by the SDNQ backend, which keeps its packed weights and its own forward, and runs on DDO's
packed `sdnq_runtime` (`--ddo-preset diffusers_leaf_offload_compat` selects the official Leaf control instead). Like
the other SDNQ runners, the text encoder uses official Diffusers leaf offload, never native VMM. Every other component
(text encoder, VAEs, schedulers, tokenizer) and the AdaLN projections read for a missing table come from the original
`--model-path` checkpoint. The opt-in model optimizations are the custom-block features of the VMM runner.
"""

import argparse
import sys
import time
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.helpers.pytorch_allocator import configure_pytorch_allocator

configure_pytorch_allocator()

from scripts.helpers.runner_logging import configure_runner_logging, quiet_qwen_processor_doc_notices

configure_runner_logging()

from scripts.helpers.runner_controls import parse_common_arguments
from scripts.helpers.transformer_attention import add_transformer_attention_argument, transformer_attention

MODEL_PATH = "MiniMaxAI/MiniMax-H3"
SDNQ_MODEL = "OzzyGT/MiniMax_H3_sdnq_dynamic_8bit"
SDNQ_REVISION = "6a7e67d658879eb0df9a093a42689e75e1891521"
LEAF_PRESET = "diffusers_leaf_offload_compat"
# Grid points of a profile build or validation: two forwards, the SDNQ profile's calibration length.
PROFILE_GRID_POINTS = 3


def sdnq_settings(args, device):
    """Select packed SDNQ offload or the Leaf control, never dense-linear or native VMM hooks."""
    from diffusers_dynamic_offloader import DynamicOffloadSettings

    settings = DynamicOffloadSettings.from_env(execution_device=device, offload_device="cpu",
                                               default_preset=args.ddo_preset, environ={})
    leaf = args.ddo_preset == LEAF_PRESET
    return replace(settings, enabled=True, plan=leaf,
                   config=replace(settings.config, execution_mode="plan" if leaf else "sdnq_runtime"))


def parse_args(argv=None):
    from scripts.helpers.minimax_h3_custom_blocks import add_custom_blocks_arguments
    from scripts.helpers.runner_reporting import add_reporting_arguments
    from scripts.minimax_h3.run_diffusers_leaf import RECIPE_PROMPT, RECIPE_SEED

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ddo-preset", default="one_shot_fast", choices=("one_shot_fast", LEAF_PRESET),
                        help="one_shot_fast: DDO sdnq_runtime (default); diffusers_leaf_offload_compat: official "
                             "Leaf control of the same SDNQ transformer.")
    add_reporting_arguments(parser)
    parser.add_argument("--model-path", default=MODEL_PATH,
                        help="Original checkpoint: text encoder, VAEs, schedulers, tokenizer and AdaLN projections.")
    parser.add_argument("--sdnq-model-path", default=SDNQ_MODEL, help="Saved SDNQ checkpoint with a transformer folder.")
    parser.add_argument("--sdnq-revision", help=f"Hub revision of the SDNQ checkpoint (default {SDNQ_REVISION[:8]} "
                                                f"for {SDNQ_MODEL}; rejected for a local folder).")
    parser.add_argument("--prompt", default=RECIPE_PROMPT)
    parser.add_argument("--width", type=int, default=864)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--num-frames", type=int, default=124,
                        help="Frames at 24 fps; snapped up to 17 * n + 5 and limited to 5-15 s by the blocks.")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=RECIPE_SEED)
    parser.add_argument("--local-files-only", action="store_true")
    add_custom_blocks_arguments(parser)
    parser.add_argument("--validate-ddo-profile", action="store_true",
                        help="Validate a pending SDNQ profile with two forwards, without decoding.")
    # Model optimizations: the same opt-in custom-block features as the VMM runner.
    parser.add_argument("--text-encoder-read-layers-only", action="store_true",
                        help="Load the text encoder with MiniMaxH3TextEncoder: only the 51 layers hidden_states[50] "
                             "needs (exact).")
    parser.add_argument("--adaln-free-transformer", action="store_true",
                        help="Load the SDNQ transformer with MiniMaxH3SplitAdaLNTransformer3DModel, which never "
                             "reads the AdaLN projections; the preparation step provides the tables.")
    parser.add_argument("--adaln-table", type=Path,
                        help="Saved AdaLN tables: loaded when they match, otherwise computed from the original "
                             "checkpoint's projections and saved here. Needs --adaln-free-transformer.")
    parser.add_argument("--vae-stream", action="store_true", help="Streamed official Leaf for the video VAE.")
    parser.add_argument("--vae-resident-decoder", action="store_true",
                        help="Keep the video VAE decoder and post_quant_conv on the GPU; the unused encoder stays "
                             "on the CPU.")
    parser.add_argument("--vae-offload-decoded-chunks", action="store_true",
                        help="Keep the latents and finished temporal decode chunks in host memory (exact).")
    parser.add_argument("--vae-denormalize-frames", type=int, metavar="FRAMES",
                        help="Revert the decoded pixel normalization FRAMES frames at a time (exact).")
    parser.add_argument("--feed-forward-chunk-size", type=int, default=0, metavar="ROWS",
                        help="Run each transformer block's feed-forward half over ROWS packed rows at a time; 0 "
                             "(default) keeps the whole-sequence pass.")
    parser.add_argument("--normalization-chunk-size", type=int, default=0, metavar="ROWS",
                        help="Run each block's RMS norm and AdaLN modulation over ROWS packed rows at a time (exact).")
    parser.add_argument("--rotary-without-concat", action="store_true",
                        help="Apply RoPE into one output instead of assembling it with torch.cat (exact).")
    parser.add_argument("--block-cache-spans", metavar="SPANS",
                        help="Approximate step cache (local block_cache module): transformer block spans whose update "
                             "is reused on --block-cache-reuse-forwards (changes the output).")
    parser.add_argument("--block-cache-reuse-forwards", metavar="FORWARDS",
                        help="Zero-based transformer forwards that reuse the span updates, such as '7-14'.")
    parser.add_argument("--block-cache-delta-dtype", choices=("float32", "same"), default="float32",
                        help="Storage dtype of the reused span updates (default float32).")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/minimax_h3_sdnq")
    add_transformer_attention_argument(parser)
    args = parse_common_arguments(parser, argv, canonical_video=True, workload_profiles=True,
                                  purge_phases=("before_run", "before_transformer", "after_run"))
    # An omitted host flag must not inherit an installed preset's purge policy.
    for phase in ("before_run", "before_transformer", "after_run"):
        if getattr(args, "purge_" + phase) is None:
            setattr(args, "purge_" + phase, False)
    local_sdnq = Path(args.sdnq_model_path).is_dir()
    if args.sdnq_revision and local_sdnq:
        parser.error("--sdnq-revision applies to a Hub checkpoint, not to a local folder.")
    if args.sdnq_revision is None and not local_sdnq and args.sdnq_model_path == SDNQ_MODEL:
        args.sdnq_revision = SDNQ_REVISION
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.width % 32 or args.height % 32:
        parser.error("--width and --height must be multiples of 32")
    if args.adaln_table is not None and not args.adaln_free_transformer:
        parser.error("--adaln-table needs --adaln-free-transformer.")
    if args.feed_forward_chunk_size < 0 or args.normalization_chunk_size < 0:
        parser.error("Chunk sizes must be nonnegative (0 disables chunking).")
    if args.vae_denormalize_frames is not None and args.vae_denormalize_frames < 1:
        parser.error("--vae-denormalize-frames must be a positive frame count.")
    if args.vae_resident_decoder and args.vae_stream:
        parser.error("--vae-resident-decoder replaces the VAE Leaf; it cannot be combined with --vae-stream.")
    if args.validate_ddo_profile and (not args.ddo_profile or args.build_ddo_profile):
        parser.error("--validate-ddo-profile requires --ddo-profile and excludes --build-ddo-profile.")
    if args.build_ddo_profile and not args.ddo_profile:
        parser.error("--build-ddo-profile requires --ddo-profile NAME.")
    if args.ddo_profile and args.ddo_preset == LEAF_PRESET:
        parser.error("The Leaf control does not use a DDO capacity profile.")
    if (args.block_cache_spans is None) != (args.block_cache_reuse_forwards is None):
        parser.error("--block-cache-spans and --block-cache-reuse-forwards must be given together.")
    if args.block_cache_spans is not None:
        if args.build_ddo_profile or args.validate_ddo_profile:
            parser.error("A profile stage runs a short schedule; run it without --block-cache-spans.")
        from block_cache import BlockCachePolicy, parse_index_list, parse_spans
        try:
            args.block_cache_policy = BlockCachePolicy(
                spans=parse_spans(args.block_cache_spans),
                reuse_forwards=parse_index_list(args.block_cache_reuse_forwards),
                delta_dtype=args.block_cache_delta_dtype).to_dict()
        except ValueError as error:
            parser.error(str(error))
    else:
        args.block_cache_policy = None
    return args


def main(argv=None):
    args = parse_args(argv)
    import diffusers
    import psutil
    import sdnq  # noqa: F401 - registers the SDNQ quantizer before the transformer loads.
    import torch
    from diffusers.hooks.group_offloading import apply_group_offloading
    from diffusers.modular_pipelines import SequentialPipelineBlocks
    from diffusers.utils.export_utils import encode_video
    from diffusers_dynamic_offloader import detect_quantized_backend_modules, enable_offload, remove_dynamic_offload
    from huggingface_hub import snapshot_download
    from transformers import Qwen2Tokenizer, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    from scripts.helpers.inference_utils import flush
    from scripts.helpers.minimax_h3_custom_blocks import load_custom_blocks
    from scripts.helpers.modular_execution_device import pin_execution_device
    from scripts.helpers.modular_progress import observe_denoise_steps
    from scripts.helpers.runner_reporting import RunnerReporting
    from scripts.helpers.windows_memory_lists import windows_memory_lists
    from scripts.minimax_h3.run_diffusers_leaf import PREPARATION_DEFAULTS

    custom, custom_blocks_metadata = load_custom_blocks(args)
    model = args.model_path
    loading = {"local_files_only": args.local_files_only}
    device, dtype = "cuda:0", torch.bfloat16
    settings = sdnq_settings(args, device)
    leaf = settings.plan
    profile_only = args.build_ddo_profile or args.validate_ddo_profile
    vae_leaf = {"offload_type": "leaf_level", "use_stream": True, "record_stream": False,
                "low_cpu_mem_usage": True, "non_blocking": False}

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
        "workflow": "t2va",
        "model": model,
        "custom_blocks": custom_blocks_metadata,
        "backend": "linear",
        "preset": args.ddo_preset,
        "ddo_enabled": True,
        "runtime": settings.execution_mode,
        "transformer_source": args.sdnq_model_path,
        "transformer_revision": args.sdnq_revision,
        "sdnq_version": version("sdnq"),
        "build_ddo_profile": args.build_ddo_profile,
        "validate_ddo_profile": args.validate_ddo_profile,
        "text_encoder_route_requested": "diffusers_leaf",
        "events": [],
        "steps": [],
        "denoise_callbacks": [],
        "workload": {
            "task": "text2video_audio",
            "prompt": args.prompt,
            "width": args.width,
            "height": args.height,
            "num_frames_requested": args.num_frames,
            "steps_requested": args.steps,
            "seed": args.seed,
            "dtype": "bfloat16",
            "transformer_storage": "saved_sdnq",
        },
        "model_optimizations": {"text_encoder_read_layers_only": args.text_encoder_read_layers_only,
                                "adaln_free_transformer": args.adaln_free_transformer,
                                "adaln_table": str(args.adaln_table) if args.adaln_table else None,
                                "vae_offload_decoded_chunks": args.vae_offload_decoded_chunks,
                                "vae_denormalize_frames": args.vae_denormalize_frames,
                                "feed_forward_chunk_size": args.feed_forward_chunk_size,
                                "normalization_chunk_size": args.normalization_chunk_size,
                                "rotary_without_concat": args.rotary_without_concat,
                                "block_cache_policy": args.block_cache_policy},
        "diffusers_source": diffusers.__file__,
    }

    with RunnerReporting(args, metrics, device) as run:
        with run.phase("metadata"):
            vae_config = custom.AutoencoderKLMiniMaxH3.load_config(model, subfolder="vae", **loading)
            audio_config = custom.AutoencoderKLMiniMaxH3Audio.load_config(model, subfolder="audio_vae", **loading)
            transformer_config = custom.MiniMaxH3Transformer3DModel.load_config(model, subfolder="transformer",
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
            sdnq_loading = {**loading, **({"revision": args.sdnq_revision} if args.sdnq_revision else {})}
            sdnq_config = custom.MiniMaxH3Transformer3DModel.load_config(args.sdnq_model_path, subfolder="transformer",
                                                                         **sdnq_loading)
            recipe = sdnq_config.get("quantization_config") or {}
            if recipe.get("quant_method") != "sdnq":
                raise ValueError("The --sdnq-model-path transformer has no saved SDNQ recipe.")
            metrics["quantization_recipe"] = {key: recipe.get(key) for key in (
                "quant_method", "sdnq_version", "weights_dtype", "group_size", "use_dynamic_quantization",
                "use_static_quantization", "use_hadamard", "hadamard_group_size", "use_quantized_matmul", "use_svd")}

        with run.phase("load_text_encoder"):
            encoder_class = (custom.MiniMaxH3TextEncoder if args.text_encoder_read_layers_only
                             else Qwen3VLForConditionalGeneration)
            text_encoder = encoder_class.from_pretrained(model, subfolder="text_encoder", dtype=dtype,
                                                         **loading).eval()
            metrics["text_encoder_class"] = type(text_encoder).__name__
            metrics["text_encoder_layers"] = len(text_encoder.model.language_model.layers)
        with run.phase("attach_text_encoder"):
            text_result = enable_offload(text_encoder, component="text_encoder", preset=LEAF_PRESET,
                                         group_offload=True, dynamic_offload=False, offload_type="leaf_level",
                                         execution_device=device, use_environment=False,
                                         record_event=run.tracker.record_event)
            prompt_pipe = stage(custom.MiniMaxH3TextEncoderStep())
            prompt_pipe.update_components(text_encoder=text_result.module, tokenizer=tokenizer, processor=processor)
        with text_result.cleanup_on_error(), run.phase("encode"):
            encoded = prompt_pipe(prompt=args.prompt, output=["prompt_embeds", "text_token_tags"])
            # Keep only downstream tensors, on CPU, before releasing the encoder.
            encoded = {key: value.cpu() if isinstance(value, torch.Tensor) else value for key, value in encoded.items()}
            run.report(text_result.metrics_snapshot(), "text_encoder")
        with run.phase("cleanup_text_encoder"):
            remove_dynamic_offload(text_encoder)
            del text_encoder, text_result, tokenizer, processor, prompt_pipe
            flush()

        with run.phase("purge_before_transformer"):
            run.purge_before_transformer()

        with run.phase("load_transformer"):
            transformer_class = (custom.MiniMaxH3SplitAdaLNTransformer3DModel if args.adaln_free_transformer
                                 else custom.MiniMaxH3Transformer3DModel)
            # The SDNQ backend loads its packed weights and keeps its own forward and dequantization; DDO must not
            # reinterpret packed tensors as dense weights.
            transformer = transformer_class.from_pretrained(
                args.sdnq_model_path, subfolder="transformer", torch_dtype=dtype, low_cpu_mem_usage=True,
                device_map="cpu", **sdnq_loading).eval()
            backend = detect_quantized_backend_modules(transformer)
            if not backend.get("sdnq_module_count"):
                raise RuntimeError("The transformer did not load SDNQ modules; refusing a dense fallback.")
            metrics["quantized_backend"] = backend
            metrics["transformer_class"] = type(transformer).__name__
            if args.feed_forward_chunk_size:
                transformer.set_feed_forward_chunk_size(args.feed_forward_chunk_size)
            if args.normalization_chunk_size:
                transformer.set_normalization_chunk_size(args.normalization_chunk_size)
            if args.rotary_without_concat:
                transformer.set_rotary_without_concat()
            scheduler = custom.MiniMaxH3Scheduler.from_pretrained(model, subfolder="scheduler", **loading)
            audio_scheduler = custom.MiniMaxH3Scheduler.from_pretrained(model, subfolder="audio_scheduler", **loading)
        with run.phase("prepare"):
            prepare = stage(custom.MiniMaxH3NoKeyframeAnchorsStep(), custom.MiniMaxH3PrepareLayoutStep(),
                            custom.MiniMaxH3PrepareLatentsStep(), custom.MiniMaxH3SetTimestepsStep())
            prepare.update_components(scheduler=scheduler, audio_scheduler=audio_scheduler)
            prepared = prepare(
                text_token_tags=encoded["text_token_tags"],
                height=args.height,
                width=args.width,
                num_frames=args.num_frames,
                num_inference_steps=PROFILE_GRID_POINTS if profile_only else args.steps,
                generator=torch.Generator("cpu").manual_seed(args.seed),
            )
            del prepare
            metrics["executed_steps"] = len(prepared.get("timesteps"))
            metrics["workload"].update(height_actual=prepared.get("height"), width_actual=prepared.get("width"),
                                       num_frames_actual=prepared.get("num_frames"),
                                       num_latent_frames=prepared.get("num_latent_frames"),
                                       num_audio_latents=prepared.get("num_audio_latents"))

        if args.adaln_free_transformer:
            snapshot_memory("before_precompute_adaln")
            with run.phase("precompute_adaln"):
                # The custom blocks' preparation step, before DDO attaches: load matching saved tables or compute
                # them from the original checkpoint's projections. A profile stage uses a short schedule, so it never
                # writes over the saved table of the full one.
                prepare_adaln = stage(custom.MiniMaxH3PrepareAdaLNStep())
                prepare_adaln.update_components(transformer=transformer)
                projections = custom.MiniMaxH3AdaLNCheckpointReader.from_pretrained(
                    model, subfolder="transformer", local_files_only=True)
                table = None if profile_only or args.adaln_table is None else str(args.adaln_table)
                metrics["adaln_precompute"] = prepare_adaln(
                    state=prepared, precompute_adaln=False, adaln_table_path=table,
                    adaln_projections=projections, output="adaln_preparation")
                metrics["adaln_precompute"]["forwards"] = len(prepared.get("row_timestep_plan"))
                del prepare_adaln, projections
            snapshot_memory("after_precompute_adaln")

        with run.phase("attach_transformer"):
            result = enable_offload(
                transformer, component="transformer", settings=settings,
                route="diffusers_group_offload" if leaf else "dynamic_offload",
                offload_type="leaf_level", use_stream=True, record_stream=False,
                profile_name=args.ddo_profile or "", build_profile=args.build_ddo_profile,
                execution_device=device, use_environment=False, record_event=run.tracker.record_event)
            if result.should_move_to_execution_device:
                transformer.to(device)
        block_cache = None
        if args.block_cache_policy is not None:
            from block_cache import BlockCachePolicy, apply_block_cache

            # Attached after DDO, so the skipped blocks' submodule hooks simply do not run on reuse forwards.
            block_cache = apply_block_cache(transformer, transformer.transformer_blocks,
                                            BlockCachePolicy.from_dict(args.block_cache_policy))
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

                denoise = stage(observe_denoise_steps(custom.MiniMaxH3DenoiseStep(), on_step))
                denoise.update_components(transformer=transformer, scheduler=scheduler,
                                          audio_scheduler=audio_scheduler)
                after_denoise = stage(custom.MiniMaxH3AfterDenoiseStep())
                with transformer_attention(transformer, args.transformer_attention, metrics), timer, \
                        result.profile_run() as profile_report:
                    # CPU readback of both latents is the completion boundary; no per-step waits.
                    denoised = denoise(state=prepared, prompt_embeds=encoded["prompt_embeds"].to(device))
                    outputs = after_denoise(state=denoised, output=["latents", "audio_latents"])
                    latents, audio_latents = outputs["latents"].cpu(), outputs["audio_latents"].cpu()
                if profile_report is not None:
                    metrics["ddo_profile"] = profile_report
                    if profile_only:
                        profile_report["build_stage"] = ("probe_pending" if profile_report.get(
                            "profile_measurement_kind") == "sdnq_baseline_probe_pending" else "final")
                metrics["denoise_through_cpu_readback_sec"] = time.perf_counter() - started
                metrics["denoise_progress_complete"] = len(metrics["denoise_callbacks"]) == metrics["executed_steps"]
                metrics["execution_timing"] = timer.snapshot(wait=args.ddo_gpu_timing)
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

        if profile_only:
            # The SDNQ profile is saved or validated; decode would not change it.
            metrics.update(status="completed", operation="sdnq_profile_build" if args.build_ddo_profile
                           else "sdnq_profile_validation")
            print(f"SDNQ profile stage complete: {metrics.get('ddo_profile')}", flush=True)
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
