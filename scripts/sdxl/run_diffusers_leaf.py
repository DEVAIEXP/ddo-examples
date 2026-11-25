"""Staged SDXL text-to-image control using official Diffusers leaf offload.

The workflow uses only the official Stable Diffusion XL Modular blocks shipped
with Diffusers; this repository adds no SDXL model code. Each top-level stage
(text encoding, preparation, denoising, decoding) runs as its own sub-pipeline,
and each component is loaded, attached, run and released in its own phase, so
every phase is measured instead of one full pipeline call. Official Diffusers
leaf-level group offloading is the offload route; `--no-leaf-offload` instead
keeps each staged text encoder and UNet fully on the GPU to measure resident
inference. No DDO offload runtime or allocator is installed. Shared reporting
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


from scripts.helpers.runner_logging import configure_runner_logging

configure_runner_logging()

from scripts.helpers.runner_controls import parse_common_arguments

# BF16 copy of stabilityai/stable-diffusion-xl-base-1.0 (exact cast of the float32 release).
MODEL_PATH = "elismasilva/stable-diffusion-xl-bf16"
NEGATIVE_PROMPT = "blurry, low quality, deformed, distorted, artifacts, watermark, text"


def parse_args(argv=None):
    from scripts.helpers.runner_reporting import add_reporting_arguments

    parser = argparse.ArgumentParser(description=__doc__)
    add_reporting_arguments(parser)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--model-variant", default=None, type=lambda value: None if value in ("", "none") else value,
                        help="Checkpoint file variant; 'none' selects the default (non-variant) weight files.")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16",
                        help="Compute dtype of every component; float16 decodes the SDXL VAE in float32.")
    parser.add_argument("--prompt", default="A capybara wearing a wizard hat, reading by candlelight, oil painting")
    parser.add_argument("--negative-prompt", default=NEGATIVE_PROMPT,
                        help="SDXL quality negative prompt; pass 'none' for the zeroed empty-prompt conditioning.")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--vae-tiling", action="store_true")
    parser.add_argument("--vae-leaf-offload", action="store_true")
    parser.add_argument("--leaf-offload", action=argparse.BooleanOptionalAction, default=True,
                        help="Official leaf offload for the text encoders and UNet; --no-leaf-offload keeps "
                             "each of them fully on the GPU during its stage.")
    parser.add_argument("--record-stream", action=argparse.BooleanOptionalAction, default=False,
                        help="Opt in to official Diffusers record_stream for streamed leaf transfers. Off by "
                             "default, like the other lab Leaf controls (streamed transfers only).")
    parser.add_argument("--no-stream-offload", action="store_true",
                        help="Use non-streamed Leaf for the text encoders and UNet.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/sdxl_base_diffusers_leaf")
    args = parse_common_arguments(parser, argv, canonical_image=True,
                                  purge_phases=("before_run", "before_transformer", "after_run"))
    if args.negative_prompt in ("", "none"):
        args.negative_prompt = None
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.width % 8 or args.height % 8:
        parser.error("--width and --height must be multiples of 8")
    if args.no_stream_offload and not args.leaf_offload:
        parser.error("--no-stream-offload requires leaf offload")
    # Diffusers accepts record_stream only together with streamed transfers.
    args.record_stream = args.record_stream and not args.no_stream_offload
    return args


def main():
    args = parse_args()
    import diffusers
    import torch
    from diffusers import AutoencoderKL, EulerDiscreteScheduler, UNet2DConditionModel
    from diffusers.guiders import ClassifierFreeGuidance
    from diffusers.hooks.group_offloading import apply_group_offloading
    from diffusers.modular_pipelines import SequentialPipelineBlocks
    from diffusers.modular_pipelines.stable_diffusion_xl.before_denoise import StableDiffusionXLInputStep
    from diffusers.modular_pipelines.stable_diffusion_xl.decoders import StableDiffusionXLDecodeStep
    from diffusers.modular_pipelines.stable_diffusion_xl.denoise import StableDiffusionXLDenoiseStep
    from diffusers.modular_pipelines.stable_diffusion_xl.encoders import StableDiffusionXLTextEncoderStep
    from diffusers.modular_pipelines.stable_diffusion_xl.modular_blocks_stable_diffusion_xl import (
        StableDiffusionXLBeforeDenoiseStep,
    )
    from diffusers_dynamic_offloader.timing import DynamicOffloadExecutionTimer
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    from scripts.helpers.inference_utils import flush
    from scripts.helpers.modular_execution_device import pin_execution_device
    from scripts.helpers.modular_progress import observe_denoise_steps
    from scripts.helpers.runner_reporting import RunnerReporting

    model = args.model_path
    loading = {"local_files_only": args.local_files_only}
    weights = {**loading, "variant": args.model_variant or None}
    device, dtype = "cuda:0", getattr(torch, args.dtype)
    offload = None if not args.leaf_offload else {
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

    def attach_stage_component(module):
        """Leaf offload, or the whole component on the GPU with --no-leaf-offload."""
        if args.leaf_offload:
            attach_leaf(module, **offload)
        else:
            module.to(device)

    metrics = {
        "runner": Path(__file__).stem,
        "variant": "base",
        "model": model,
        "model_variant": args.model_variant or None,
        "modular_blocks": {
            "source": "diffusers.modular_pipelines.stable_diffusion_xl",
            "diffusers_version": diffusers.__version__,
        },
        "backend": "official_diffusers_leaf" if args.leaf_offload else "resident",
        "ddo_enabled": False,
        "offload": offload,
        "events": [],
        "steps": [],
        "denoise_callbacks": [],
        "workload": {
            "task": "text2img",
            "prompt": args.prompt,
            "negative_prompt": args.negative_prompt,
            "width": args.width,
            "height": args.height,
            "steps_requested": args.steps,
            "guidance_scale": args.guidance_scale,
            "seed": args.seed,
            "dtype": args.dtype,
            "vae_tiling": args.vae_tiling,
        },
        "diffusers_source": diffusers.__file__,
    }

    with RunnerReporting(args, metrics, device) as run:
        with run.phase("metadata"):
            # Preparation runs without the VAE; its latent layout comes from the
            # blocks' defaults, so confirm the checkpoint matches them first.
            vae_config = AutoencoderKL.load_config(model, subfolder="vae", **loading)
            vae_scale_factor = 2 ** (len(vae_config["block_out_channels"]) - 1)
            if (vae_scale_factor, vae_config["latent_channels"]) != (8, 4):
                raise ValueError("Expected an SDXL VAE with scale factor 8 and 4 latent channels.")
            # AutoencoderKL tiles only outputs larger than its configured sample
            # size; refuse a tiling request that would silently do nothing.
            tile_size = vae_config.get("sample_size")
            if args.vae_tiling and max(args.width, args.height) <= tile_size:
                raise ValueError(f"--vae-tiling has no effect at {args.width}x{args.height}: this VAE tiles only "
                                 f"outputs larger than {tile_size} px")
            # The SDXL VAE overflows in float16, and the official decode block would
            # then cast the attached module to float32 in place. Load it in float32
            # up front instead. BFloat16 has the float32 exponent range and decodes
            # without that upcast.
            vae_dtype = torch.float32 if dtype == torch.float16 and vae_config.get("force_upcast") else dtype
            metrics["vae_config"] = {"force_upcast": vae_config.get("force_upcast"),
                                     "scaling_factor": vae_config.get("scaling_factor")}
            guider = ClassifierFreeGuidance(guidance_scale=args.guidance_scale)

        with run.phase("load_text_encoder"):
            text_encoder = CLIPTextModel.from_pretrained(
                model, subfolder="text_encoder", torch_dtype=dtype, **weights,
            ).eval()
            text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
                model, subfolder="text_encoder_2", torch_dtype=dtype, **weights,
            ).eval()
            tokenizer = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer", **loading)
            tokenizer_2 = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer_2", **loading)
        with run.phase("attach_text_encoder"):
            attach_stage_component(text_encoder)
            attach_stage_component(text_encoder_2)
            prompt_pipe = pin_execution_device(StableDiffusionXLTextEncoderStep().init_pipeline(), device)
            prompt_pipe.update_components(text_encoder=text_encoder, text_encoder_2=text_encoder_2,
                                          tokenizer=tokenizer, tokenizer_2=tokenizer_2, guider=guider)
        with run.phase("encode"):
            encoded = prompt_pipe(
                prompt=args.prompt,
                negative_prompt=args.negative_prompt,
                output=["prompt_embeds", "negative_prompt_embeds",
                        "pooled_prompt_embeds", "negative_pooled_prompt_embeds"],
            )
            # Keep only downstream tensors, on CPU, before releasing the encoders.
            encoded = {key: value.cpu() if isinstance(value, torch.Tensor) else value for key, value in encoded.items()}
        with run.phase("cleanup_text_encoder"):
            del text_encoder, text_encoder_2, tokenizer, tokenizer_2, prompt_pipe
            flush()

        with run.phase("purge_before_unet"):
            run.purge_before_transformer()

        with run.phase("load_unet"):
            unet = UNet2DConditionModel.from_pretrained(
                model, subfolder="unet", torch_dtype=dtype, low_cpu_mem_usage=True, **weights,
            ).eval()
            scheduler = EulerDiscreteScheduler.from_pretrained(model, subfolder="scheduler", **loading)
        with run.phase("attach_unet"):
            attach_stage_component(unet)
        with run.phase("prepare"):
            prepare_blocks = SequentialPipelineBlocks.from_blocks_dict(
                {"input": StableDiffusionXLInputStep(), "before_denoise": StableDiffusionXLBeforeDenoiseStep()}
            )
            prepare = pin_execution_device(prepare_blocks.init_pipeline(), device)
            prepare.update_components(unet=unet, scheduler=scheduler, guider=guider)
            # The official SDXL blocks consume conditioning on its current device and
            # do not move it; the encode phase kept it on CPU, so send it explicitly.
            conditioning = {key: value.to(device) if isinstance(value, torch.Tensor) else value
                            for key, value in encoded.items()}
            prepared = prepare(
                **conditioning,
                height=args.height,
                width=args.width,
                num_inference_steps=args.steps,
                generator=torch.Generator().manual_seed(args.seed),
            )
            # Drop CPU conditioning and the preparation pipeline before denoise.
            del encoded, conditioning, prepare, prepare_blocks
            metrics["executed_steps"] = prepared.get("num_inference_steps")
            metrics["workload"].update(latent_shape=list(prepared.get("latents").shape))

        with run.phase("denoise"):
            last_callback = time.perf_counter()
            started = last_callback
            timer = DynamicOffloadExecutionTimer(enabled=args.ddo_gpu_timing, device=torch.device(device))

            def on_step(execution_timer=timer):
                nonlocal last_callback
                execution_timer.mark_step()
                now = time.perf_counter()
                elapsed = now - last_callback
                metrics["denoise_callbacks"].append(
                    {
                        "step": len(metrics["denoise_callbacks"]) + 1,
                        "callback_interval_sec": elapsed,
                        "scope": "asynchronous_host_progress",
                    }
                )
                last_callback = now
                if args.show_denoise_steps:
                    print(f"Step {len(metrics['denoise_callbacks'])}: {elapsed:.3f} s (host progress)", flush=True)

            # init_pipeline runs the instance it is given; the public `blocks`
            # property returns a copy, so observe the instance before init.
            denoise = pin_execution_device(
                observe_denoise_steps(StableDiffusionXLDenoiseStep(), on_step).init_pipeline(), device
            )
            denoise.update_components(unet=unet, scheduler=scheduler, guider=guider)
            with timer:
                # CPU readback is the completion boundary; no per-step waits.
                latent = denoise(state=prepared, output="latents").cpu()
            metrics["denoise_through_cpu_readback_sec"] = time.perf_counter() - started
            # Step intervals are complete only if every executed step was observed.
            metrics["denoise_progress_complete"] = len(metrics["denoise_callbacks"]) == metrics["executed_steps"]
            # Resolve the final event only once, when explicitly requested.
            metrics["execution_timing"] = timer.snapshot(wait=args.ddo_gpu_timing)
        with run.phase("cleanup_unet"):
            # Remove all state/component references, not just the module variable.
            del unet, prepared, denoise, scheduler, guider, timer, on_step
            flush()

        with run.phase("load_vae"):
            vae = AutoencoderKL.from_pretrained(model, subfolder="vae", torch_dtype=vae_dtype, **weights).eval()
            if args.vae_tiling:
                vae.enable_tiling()
        with run.phase("attach_vae"):
            if args.vae_leaf_offload:
                attach_leaf(vae, offload_type="leaf_level", use_stream=False)
            else:
                vae.to(device)
            metrics["vae_decode_route"] = "diffusers_leaf" if args.vae_leaf_offload else "resident"
            metrics["executed_controls"] = {
                "vae_offload": metrics["vae_decode_route"],
                "vae_offload_use_stream": False,
                "vae_tiling": bool(vae.use_tiling),
                "vae_class": type(vae).__name__,
                "vae_dtype": str(vae_dtype).removeprefix("torch."),
            }
            decode = pin_execution_device(StableDiffusionXLDecodeStep().init_pipeline(), device)
            decode.update_components(vae=vae)
        with run.phase("decode"):
            # The official decode reads the latent device and dtype as given.
            image = decode(latents=latent.to(device=device, dtype=vae_dtype), output="images")[0]
            # Native postprocessing already materializes a CPU image.
            del latent
        with run.phase("cleanup_vae"):
            del decode, vae
            flush()
        with run.phase("save_image"):
            args.output_dir.mkdir(parents=True, exist_ok=True)
            image.save(args.output_dir / "image.png")
            del image


if __name__ == "__main__":
    main()
