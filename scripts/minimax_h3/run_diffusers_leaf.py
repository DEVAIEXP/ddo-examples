"""Staged MiniMax-H3 text-to-video+audio (`t2va`) control using official Diffusers leaf offload.

The workflow comes from the local MiniMax-H3 custom blocks (adapted from the
official Diffusers 0.43.0 integration). Each stage runs as its own
sub-pipeline, and each component is loaded, attached, run and released in its
own phase: text encoding, preparation, denoising, video decoding and audio
decoding. The defaults follow the diffusers-recipes `t2v_base_example.py`
workload. Official Diffusers leaf-level group offloading is the offload route
for the text encoder, transformer and video VAE; the audio VAE is small and
resident. No DDO offload runtime or allocator is installed. Shared reporting
and optional DDO timing/Windows lifecycle helpers are instrumentation only.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.helpers.pytorch_allocator import configure_pytorch_allocator

configure_pytorch_allocator()


from scripts.helpers.runner_logging import configure_runner_logging, quiet_qwen_processor_doc_notices

configure_runner_logging()

from scripts.helpers.runner_controls import parse_common_arguments

MODEL_PATH = "MiniMaxAI/MiniMax-H3"
# Prompt, canvas, frames, steps and seed of the diffusers-recipes t2v_base_example.py
# (asomoza/diffusers-recipes at 403045e8d7da3b6f42ca9ee05483c0fb4bf21239), verbatim.
RECIPE_PROMPT = """integrated_multimodal_description: Live-action overhead shot looking straight down at a polished dark wooden table under bright even studio light. Many white dominoes stand on end in tightly packed lines, and those lines are laid out so that together they form large block capital letters spelling "DIFFUSERS". At the start the camera is close in over the very first domino at the left end of the word, so only that domino and a few of its neighbours fill the frame. The dominoes spelling "DIFFUSERS" are the only text in the shot. [0s-0.8s] Everything is completely still and a single index finger rests lightly against the first standing domino. [0.8s-1.2s] The finger tips the first domino over and then lifts away out of the frame. [1.2s-4.0s] The dominoes topple one after another in one continuous chain that runs away along the lines, and at the same time the camera pulls straight back overhead at a steady slow speed, so that more and more of the layout comes into view as the falling chain travels through it. [4.0s-5.1s] All action is over. Every domino is lying flat, the camera has stopped moving, and the fallen white dominoes clearly spell "DIFFUSERS" across the dark table. Nothing moves and nothing else happens for the rest of the shot.

overall_soundscape: A quiet room tone for the first beat. A single soft tap as the finger tips the first domino over, then immediately a rapid cascade of sharp wooden clicks as each domino strikes the next, running away from the microphone in a steady quick rhythm. The cascade finishes as the last domino lands, leaving only the quiet room tone for the rest of the shot.

non_diegetic_music: No music during the first beat. A light playful pizzicato string figure enters as the chain starts falling and keeps pace with the cascade. Over the last second it resolves onto one clean final chord that lands on the last frame."""
RECIPE_SEED = 2236370900
# Geometry the preparation stage takes from pipeline defaults while no VAE or
# transformer is loaded; the metadata phase checks the checkpoint against it.
PREPARATION_DEFAULTS = {"vae_latent_channels": 24, "vae_clip_length": 17, "audio_sampling_rate": 32000,
                        "audio_latent_channels": 32, "patch_size": [1, 2, 2]}


def parse_args(argv=None):
    from scripts.helpers.minimax_h3_custom_blocks import add_custom_blocks_arguments
    from scripts.helpers.runner_reporting import add_reporting_arguments

    parser = argparse.ArgumentParser(description=__doc__)
    add_reporting_arguments(parser)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--prompt", default=RECIPE_PROMPT)
    parser.add_argument("--width", type=int, default=864)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--num-frames", type=int, default=124,
                        help="Frames at 24 fps; snapped up to 17 * n + 5 and limited to 5-15 s by the blocks.")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=RECIPE_SEED)
    parser.add_argument("--local-files-only", action="store_true")
    add_custom_blocks_arguments(parser)
    parser.add_argument("--record-stream", action=argparse.BooleanOptionalAction, default=False,
                        help="Opt in to official Diffusers record_stream for streamed leaf transfers. Off by "
                             "default, like the other lab Leaf controls (streamed transfers only).")
    parser.add_argument("--no-stream-offload", action="store_true",
                        help="Use non-streamed Leaf for the text encoder and transformer.")
    parser.add_argument("--text-encoder-read-layers-only", action="store_true",
                        help="Load the original text encoder with the custom blocks' MiniMaxH3TextEncoder, which "
                             "builds only the 51 Qwen3-VL layers hidden_states[50] needs and never reads the others "
                             "(exact). Off by default: the baseline.")
    parser.add_argument("--precompute-adaln", action="store_true",
                        help="Let the custom blocks' AdaLN preparation step precompute the modulation tables and "
                             "release the projections of the original transformer class (exact; refs "
                             "huggingface/diffusers#15302). Off by default: the baseline.")
    parser.add_argument("--adaln-free-transformer", action="store_true",
                        help="Load the original transformer checkpoint with the custom blocks' "
                             "MiniMaxH3SplitAdaLNTransformer3DModel, which never reads the AdaLN projections; the "
                             "preparation step then always provides the tables (exact).")
    parser.add_argument("--adaln-table", type=Path,
                        help="Saved AdaLN tables (safetensors) for the preparation step: loaded when they match, "
                             "otherwise computed and saved here. Implies --precompute-adaln for the original class.")
    parser.add_argument("--vae-stream", action="store_true",
                        help="Streamed Leaf for the video VAE, like the text encoder and transformer; the default "
                             "non-streamed VAE Leaf is the baseline.")
    parser.add_argument("--vae-offload-decoded-chunks", action="store_true",
                        help="Keep the latents and finished temporal decode chunks in host memory, so device memory "
                             "holds one chunk and its blend overlap (exact; refs huggingface/diffusers#15119).")
    parser.add_argument("--vae-resident-decoder", action="store_true",
                        help="Keep the video VAE decoder and post_quant_conv on the GPU instead of Leaf; the unused "
                             "encoder stays on the CPU. Needs the device memory that chunk offload frees.")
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
    parser.add_argument("--scheduler-solver", choices=("euler", "sigma_2m"), default="euler",
                        help="Sampler update of both schedulers: euler (default, the released update) or the opt-in "
                             "second-order multistep sigma_2m (one forward per step; changes the output).")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/minimax_h3_diffusers_leaf")
    args = parse_common_arguments(parser, argv, canonical_video=True,
                                  purge_phases=("before_run", "before_transformer", "after_run"))
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.feed_forward_chunk_size < 0:
        parser.error("--feed-forward-chunk-size must be nonnegative (0 disables chunking).")
    if args.normalization_chunk_size < 0:
        parser.error("--normalization-chunk-size must be nonnegative (0 disables chunking).")
    if args.vae_denormalize_frames is not None and args.vae_denormalize_frames < 1:
        parser.error("--vae-denormalize-frames must be a positive frame count.")
    if args.width % 32 or args.height % 32:
        parser.error("--width and --height must be multiples of 32")
    # Diffusers accepts record_stream only together with streamed transfers.
    args.record_stream = args.record_stream and not args.no_stream_offload
    if args.adaln_table is not None and not args.adaln_free_transformer:
        args.precompute_adaln = True
    if args.vae_resident_decoder and args.vae_stream:
        parser.error("--vae-resident-decoder replaces the VAE Leaf; it cannot be combined with --vae-stream.")
    return args


def main():
    args = parse_args()
    import diffusers
    import torch
    from diffusers.hooks.group_offloading import apply_group_offloading
    from diffusers.modular_pipelines import ComponentSpec, SequentialPipelineBlocks
    from diffusers.utils.export_utils import encode_video
    from diffusers_dynamic_offloader.timing import DynamicOffloadExecutionTimer
    from huggingface_hub import snapshot_download
    from transformers import Qwen2Tokenizer, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    from scripts.helpers.inference_utils import flush
    from scripts.helpers.minimax_h3_custom_blocks import load_custom_blocks
    from scripts.helpers.modular_execution_device import pin_execution_device
    from scripts.helpers.modular_progress import observe_denoise_steps
    from scripts.helpers.runner_reporting import RunnerReporting
    from scripts.helpers.windows_memory_lists import windows_memory_lists

    custom, custom_blocks_metadata = load_custom_blocks(args)
    model = args.model_path
    loading = {"local_files_only": args.local_files_only}
    device, dtype = "cuda:0", torch.bfloat16
    offload = {
        "offload_type": "leaf_level",
        "use_stream": not args.no_stream_offload,
        "record_stream": args.record_stream,
        "low_cpu_mem_usage": not args.no_stream_offload,
        "non_blocking": False,
    }

    def attach_leaf(module, **options):
        """Official Diffusers leaf-level group offloading on one component."""
        apply_group_offloading(module, onload_device=torch.device(device), offload_device=torch.device("cpu"),
                               **options)

    def snapshot_memory(label):
        """Windows memory lists and this process's RSS at a phase boundary (read-only; None when unavailable)."""
        import psutil

        metrics.setdefault("memory_lists", {})[label] = {
            "lists": windows_memory_lists(),
            "process_rss_gib": psutil.Process().memory_info().rss / 2**30,
        }

    def stage(*blocks):
        """One sub-pipeline over local blocks, pinned to the execution device."""
        composite = (SequentialPipelineBlocks.from_blocks_dict({type(block).__name__: block for block in blocks})
                     if len(blocks) > 1 else blocks[0])
        return pin_execution_device(composite.init_pipeline(), device)

    metrics = {
        "runner": Path(__file__).stem,
        "workflow": "t2va",
        "model": model,
        "custom_blocks": custom_blocks_metadata,
        "backend": "official_diffusers_leaf",
        "ddo_enabled": False,
        "offload": offload,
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
        },
        "model_optimizations": {"precompute_adaln": args.precompute_adaln,
                                "adaln_free_transformer": args.adaln_free_transformer,
                                "adaln_table": str(args.adaln_table) if args.adaln_table else None,
                                "text_encoder_read_layers_only": args.text_encoder_read_layers_only,
                                "vae_stream": args.vae_stream,
                                "vae_offload_decoded_chunks": args.vae_offload_decoded_chunks,
                                "vae_resident_decoder": args.vae_resident_decoder,
                                "vae_denormalize_frames": args.vae_denormalize_frames,
                                "feed_forward_chunk_size": args.feed_forward_chunk_size,
                                "normalization_chunk_size": args.normalization_chunk_size,
                                "inplace_residuals": args.inplace_residuals,
                                "rotary_without_concat": args.rotary_without_concat,
                                "scheduler_solver": args.scheduler_solver},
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
            # The processor subfolder has no model config, and loading it by repository ID
            # makes its tokenizer look one up; load both from the resolved local folders.
            model_root = Path(model)
            if not model_root.is_dir():
                model_root = Path(snapshot_download(model, allow_patterns=["tokenizer/*", "processor/*"], **loading))
            metrics["resolved_model_root"] = str(model_root)
            # Small and quick: fail here, before the 62 GiB text encoder is touched.
            tokenizer = Qwen2Tokenizer.from_pretrained(model_root / "tokenizer")
            with quiet_qwen_processor_doc_notices():
                processor = Qwen3VLProcessor.from_pretrained(model_root / "processor")

        with run.phase("load_text_encoder"):
            encoder_class = (custom.MiniMaxH3TextEncoder if args.text_encoder_read_layers_only
                             else Qwen3VLForConditionalGeneration)
            text_encoder = encoder_class.from_pretrained(
                model, subfolder="text_encoder", dtype=dtype, **loading,
            ).eval()
            metrics["text_encoder_class"] = type(text_encoder).__name__
            metrics["text_encoder_layers"] = len(text_encoder.model.language_model.layers)
        with run.phase("attach_text_encoder"):
            prompt_pipe = stage(custom.MiniMaxH3TextEncoderStep())
            # The block calls `text_encoder.model` for hidden_states[50]; the language-model
            # head is never used and stays on the CPU, as in the diffusers-recipes offload recipe.
            attach_leaf(text_encoder.model, **offload)
            prompt_pipe.update_components(text_encoder=text_encoder, tokenizer=tokenizer, processor=processor)
        with run.phase("encode"):
            encoded = prompt_pipe(prompt=args.prompt, output=["prompt_embeds", "text_token_tags"])
            # Keep only downstream tensors, on CPU, before releasing the encoder.
            encoded = {key: value.cpu() if isinstance(value, torch.Tensor) else value for key, value in encoded.items()}
        with run.phase("cleanup_text_encoder"):
            del text_encoder, tokenizer, processor, prompt_pipe
            flush()

        with run.phase("purge_before_transformer"):
            run.purge_before_transformer()

        with run.phase("load_transformer"):
            # Loaded through a ComponentSpec, so the pipeline records where it came from and the AdaLN preparation
            # step can read the projections from the same checkpoint when it has to build a table.
            transformer_class = (custom.MiniMaxH3SplitAdaLNTransformer3DModel if args.adaln_free_transformer
                                 else custom.MiniMaxH3Transformer3DModel)
            transformer = ComponentSpec(name="transformer", type_hint=transformer_class,
                                        pretrained_model_name_or_path=model, subfolder="transformer").load(
                dtype=dtype, low_cpu_mem_usage=True, **loading).eval()
            metrics["transformer_class"] = type(transformer).__name__
            if args.feed_forward_chunk_size:
                transformer.set_feed_forward_chunk_size(args.feed_forward_chunk_size)
            if args.normalization_chunk_size:
                transformer.set_normalization_chunk_size(args.normalization_chunk_size)
            if args.inplace_residuals:
                transformer.set_inplace_residuals()
            if args.rotary_without_concat:
                transformer.set_rotary_without_concat()
            scheduler = custom.MiniMaxH3Scheduler.from_pretrained(model, subfolder="scheduler",
                                                                  solver=args.scheduler_solver, **loading)
            audio_scheduler = custom.MiniMaxH3Scheduler.from_pretrained(
                model, subfolder="audio_scheduler", solver=args.scheduler_solver, **loading)
        with run.phase("prepare"):
            # Preparation needs only the schedulers; the transformer is attached afterwards.
            prepare = stage(custom.MiniMaxH3NoKeyframeAnchorsStep(), custom.MiniMaxH3PrepareLayoutStep(),
                            custom.MiniMaxH3PrepareLatentsStep(), custom.MiniMaxH3SetTimestepsStep())
            prepare.update_components(scheduler=scheduler, audio_scheduler=audio_scheduler)
            prepared = prepare(
                text_token_tags=encoded["text_token_tags"],
                height=args.height,
                width=args.width,
                num_frames=args.num_frames,
                num_inference_steps=args.steps,
                generator=torch.Generator("cpu").manual_seed(args.seed),
            )
            del prepare
            metrics["executed_steps"] = len(prepared.get("timesteps"))
            metrics["workload"].update(height_actual=prepared.get("height"), width_actual=prepared.get("width"),
                                       num_frames_actual=prepared.get("num_frames"),
                                       num_latent_frames=prepared.get("num_latent_frames"),
                                       num_audio_latents=prepared.get("num_audio_latents"))

        if args.precompute_adaln or args.adaln_free_transformer:
            snapshot_memory("before_precompute_adaln")
            with run.phase("precompute_adaln"):
                # The custom blocks' preparation step: load matching saved tables, or compute them (reading the
                # projections from the transformer's checkpoint for the AdaLN-free class) and optionally save them.
                # Before the offload hooks, which the original class's projections would otherwise confuse.
                prepare_adaln = stage(custom.MiniMaxH3PrepareAdaLNStep())
                prepare_adaln.update_components(transformer=transformer)
                metrics["adaln_precompute"] = prepare_adaln(
                    state=prepared, precompute_adaln=args.precompute_adaln,
                    adaln_table_path=str(args.adaln_table) if args.adaln_table else None,
                    output="adaln_preparation")
                metrics["adaln_precompute"]["forwards"] = len(prepared.get("row_timestep_plan"))
                del prepare_adaln
            snapshot_memory("after_precompute_adaln")

        with run.phase("attach_transformer"):
            # After any AdaLN precomputation: the offload hooks then never see the released projections, and the
            # lazy-prefetching trace records only layers that every forward runs.
            attach_leaf(transformer, **offload)

        with run.phase("denoise"):
            last_callback = time.perf_counter()
            started = last_callback
            timer = DynamicOffloadExecutionTimer(enabled=args.ddo_gpu_timing, device=torch.device(device))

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
                    print(f"Step {len(metrics['denoise_callbacks'])}: {elapsed:.3f} s (host progress)", flush=True)

            # init_pipeline runs the instance it is given; the public `blocks`
            # property returns a copy, so observe the loop instance before init.
            denoise = stage(observe_denoise_steps(custom.MiniMaxH3DenoiseStep(), on_step))
            denoise.update_components(transformer=transformer, scheduler=scheduler, audio_scheduler=audio_scheduler)
            after_denoise = stage(custom.MiniMaxH3AfterDenoiseStep())
            with timer:
                # The denoise loop consumes conditioning on its current device; the
                # encode phase kept it on CPU, so send it explicitly. CPU readback of
                # both latents is the completion boundary; no per-step waits.
                denoised = denoise(state=prepared, prompt_embeds=encoded["prompt_embeds"].to(device))
                result = after_denoise(state=denoised, output=["latents", "audio_latents"])
                latents, audio_latents = result["latents"].cpu(), result["audio_latents"].cpu()
            metrics["denoise_through_cpu_readback_sec"] = time.perf_counter() - started
            # Step intervals are complete only if every executed step was observed.
            metrics["denoise_progress_complete"] = len(metrics["denoise_callbacks"]) == metrics["executed_steps"]
            metrics["execution_timing"] = timer.snapshot(wait=args.ddo_gpu_timing)
        with run.phase("cleanup_transformer"):
            transformer.clear_adaln_modulation()
            # Remove all state/component references, not just the module variable.
            del transformer, prepared, denoise, after_denoise, denoised, scheduler, audio_scheduler, result
            del encoded, timer, on_step
            flush()

        with run.phase("load_vae"):
            # The checkpoint stores the video VAE in float32; like the official
            # load_components(dtype=torch.bfloat16), load it in bfloat16.
            vae = custom.AutoencoderKLMiniMaxH3.from_pretrained(model, subfolder="vae", torch_dtype=dtype,
                                                                **loading).eval()
        with run.phase("attach_vae"):
            # The 2.6 B-parameter video VAE does not fit an 8 GiB card with its activations.
            if args.vae_resident_decoder:
                # t2va only decodes: post_quant_conv and the decoder are all `decode` runs.
                vae.post_quant_conv.to(device)
                vae.decoder.to(device)
                metrics["vae_decode_route"] = "resident_decoder"
            elif args.vae_stream:
                attach_leaf(vae, **offload)
                metrics["vae_decode_route"] = "diffusers_leaf_stream"
            else:
                attach_leaf(vae, offload_type="leaf_level", use_stream=False)
                metrics["vae_decode_route"] = "diffusers_leaf"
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
