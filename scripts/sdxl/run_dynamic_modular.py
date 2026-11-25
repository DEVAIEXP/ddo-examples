"""Phase-staged SDXL text-to-image runner with DDO linear offload.

Runs the official Stable Diffusion XL Modular blocks from Diffusers stage by
stage, like the SDXL Leaf control: each component is loaded, attached through
DDO, run, reported and released in its own measured phase. The UNet is loaded
with DDO's component loader and attached on the linear runtime.

The linear runtime streams dense linear weights. The UNet also holds dense
convolutions above the small-tensor threshold; they stay resident on the GPU
for the attachment through DDO's ``resident_unmanaged_parameters`` opt-in
(streaming them saved little memory for a small slowdown).

``--ddo-profile NAME`` selects a saved DDO capacity profile for the UNet
budget; ``--build-ddo-profile`` calibrates it from this denoise workload and
stops before decoding. ``--ddo-preset off`` runs every component resident with
no DDO hooks (the ``official-resident`` route), and the compatibility presets
attach official Diffusers group offload through DDO.
"""

import argparse
import sys
import time
from contextlib import nullcontext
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
LINEAR_PRESETS = ("auto", "one_shot_fast", "low_ram_safe", "warm_process", "wsl_compat")
# No DDO runtime: official Diffusers group offload through DDO, or no offload (resident).
COMPAT_PRESETS = ("diffusers_offload_compat", "diffusers_leaf_offload_compat", "off")


def parse_args(argv=None):
    from scripts.helpers.runner_reporting import add_reporting_arguments

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ddo-preset", default="auto")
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
    parser.add_argument("--vae-resident", action="store_true",
                        help="Override the preset VAE policy with resident decode.")
    parser.add_argument("--vae-leaf-offload", action="store_true",
                        help="Explicit leaf override; auto/one_shot_fast/low_ram_safe already select leaf without stream.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/sdxl_base_linear")
    args = parse_common_arguments(parser, argv, canonical_image=True, workload_profiles=True)
    if args.negative_prompt in ("", "none"):
        args.negative_prompt = None
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.width % 8 or args.height % 8:
        parser.error("--width and --height must be multiples of 8")
    if args.vae_resident and args.vae_leaf_offload:
        parser.error("--vae-resident and --vae-leaf-offload are mutually exclusive")
    if args.ddo_preset not in LINEAR_PRESETS + COMPAT_PRESETS:
        parser.error(f"--ddo-preset must be one of: {', '.join(LINEAR_PRESETS + COMPAT_PRESETS)}")
    return args


def offload_settings(args, device):
    """One DDO settings object for every component, with name-family policy matching.

    SDXL names its components text_encoder_2 and unet, which the preset policies
    do not list by exact name; pattern matching gives them the text-encoder and
    denoiser policies instead of a silent fallback.
    """
    from diffusers_dynamic_offloader import DynamicOffloadSettings

    return DynamicOffloadSettings.from_env(execution_device=device, offload_device="cpu",
                                           default_preset=args.ddo_preset, environ={},
                                           component_policy_patterns=True)


def unet_offload_options(args):
    """Extra keyword arguments for enable_offload on the UNet; DDO owns the policy."""
    if args.ddo_preset in COMPAT_PRESETS:
        # DDO resolves the component route (official group offload or resident); no linear runtime.
        return {}
    options = {"resident_unmanaged_parameters": True}
    if args.ddo_profile:
        # A zero fixed budget lets DDO resolve the named capacity profile.
        options["resident_module_budget_gb"] = 0.0
    return options


def main():
    args = parse_args()
    import diffusers
    import torch
    from diffusers import AutoencoderKL, EulerDiscreteScheduler, UNet2DConditionModel
    from diffusers.guiders import ClassifierFreeGuidance
    from diffusers.modular_pipelines import SequentialPipelineBlocks
    from diffusers.modular_pipelines.stable_diffusion_xl.before_denoise import StableDiffusionXLInputStep
    from diffusers.modular_pipelines.stable_diffusion_xl.decoders import StableDiffusionXLDecodeStep
    from diffusers.modular_pipelines.stable_diffusion_xl.denoise import StableDiffusionXLDenoiseStep
    from diffusers.modular_pipelines.stable_diffusion_xl.encoders import StableDiffusionXLTextEncoderStep
    from diffusers.modular_pipelines.stable_diffusion_xl.modular_blocks_stable_diffusion_xl import (
        StableDiffusionXLBeforeDenoiseStep,
    )
    from diffusers_dynamic_offloader import enable_offload, from_pretrained_with_dynamic_offload, remove_dynamic_offload
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    from scripts.helpers.inference_utils import flush
    from scripts.helpers.modular_execution_device import pin_execution_device
    from scripts.helpers.modular_progress import observe_denoise_steps
    from scripts.helpers.runner_reporting import RunnerReporting

    model = args.model_path
    loading = {"local_files_only": args.local_files_only}
    weights = {**loading, "variant": args.model_variant or None}
    device, dtype = "cuda:0", getattr(torch, args.dtype)
    metrics = {
        "runner": Path(__file__).stem,
        "variant": "base",
        "model": model,
        "model_variant": args.model_variant or None,
        "modular_blocks": {
            "source": "diffusers.modular_pipelines.stable_diffusion_xl",
            "diffusers_version": diffusers.__version__,
        },
        "backend": "linear",
        "requested_preset": args.ddo_preset,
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

    settings = offload_settings(args, device)

    def attach(module, component, **options):
        return enable_offload(module, settings=settings, component=component, execution_device=device,
                              use_environment=False,
                              record_event=run.tracker.record_event, **options)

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
            text_result = attach(text_encoder, "text_encoder")
            text_result_2 = attach(text_encoder_2, "text_encoder_2")
            prompt_pipe = pin_execution_device(StableDiffusionXLTextEncoderStep().init_pipeline(), device)
            prompt_pipe.update_components(text_encoder=text_result.module, text_encoder_2=text_result_2.module,
                                          tokenizer=tokenizer, tokenizer_2=tokenizer_2, guider=guider)
        with text_result.cleanup_on_error(), text_result_2.cleanup_on_error(), run.phase("encode"):
            encoded = prompt_pipe(
                prompt=args.prompt,
                negative_prompt=args.negative_prompt,
                output=["prompt_embeds", "negative_prompt_embeds",
                        "pooled_prompt_embeds", "negative_pooled_prompt_embeds"],
            )
            # Keep only downstream tensors, on CPU, before releasing the encoders.
            encoded = {key: value.cpu() if isinstance(value, torch.Tensor) else value for key, value in encoded.items()}
            run.report(text_result.metrics_snapshot(), "text_encoder")
            run.report(text_result_2.metrics_snapshot(), "text_encoder_2")
        with run.phase("cleanup_text_encoder"):
            remove_dynamic_offload(text_encoder)
            remove_dynamic_offload(text_encoder_2)
            del text_encoder, text_encoder_2, text_result, text_result_2, tokenizer, tokenizer_2, prompt_pipe
            flush()

        with run.phase("purge_before_unet"):
            run.purge_before_transformer()

        with run.phase("load_unet"):
            unet = from_pretrained_with_dynamic_offload(
                model, model_loader=UNet2DConditionModel, apply_dynamic=False, subfolder="unet",
                torch_dtype=dtype, low_cpu_mem_usage=True, device_map="cpu", **weights,
            ).module.eval()
            scheduler = EulerDiscreteScheduler.from_pretrained(model, subfolder="scheduler", **loading)
        with run.phase("attach_unet"):
            result = enable_offload(
                unet,
                settings=settings,
                component="unet",
                profile_name=args.ddo_profile or "",
                build_profile=args.build_ddo_profile,
                **unet_offload_options(args),
                execution_device=device,
                use_environment=False,
                record_event=run.tracker.record_event,
            )
        with result.cleanup_on_error():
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
                timer = result.execution_timer(enabled=args.ddo_gpu_timing)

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

                denoise = pin_execution_device(
                    observe_denoise_steps(StableDiffusionXLDenoiseStep(), on_step).init_pipeline(), device
                )
                denoise.update_components(unet=unet, scheduler=scheduler, guider=guider)
                with result.profile_run() as profile_report, timer:
                    # CPU readback is the completion boundary; no per-step waits.
                    latent = denoise(state=prepared, output="latents").cpu()
                if profile_report is not None:
                    metrics["ddo_profile"] = profile_report
                metrics["denoise_through_cpu_readback_sec"] = time.perf_counter() - started
                metrics["denoise_progress_complete"] = len(metrics["denoise_callbacks"]) == metrics["executed_steps"]
                # Resolve the final event only once, when explicitly requested.
                metrics["execution_timing"] = timer.snapshot(wait=args.ddo_gpu_timing)
            with run.phase("collect_unet"):
                run.report(
                    result.metrics_snapshot(
                        collect_completed=True,
                        execution_timing=timer if args.ddo_gpu_timing else None,
                    ),
                    "unet",
                )
        with run.phase("cleanup_unet"):
            remove_dynamic_offload(unet)
            # Remove all state/component references, not just the module variable.
            del result, unet, prepared, denoise, scheduler, guider, timer, on_step
            flush()

        if args.build_ddo_profile:
            # Calibration measures the denoise workload only; no image is decoded.
            metrics["operation"] = "capacity_profile_calibration"
            print(f"Capacity profile calibration complete: {metrics.get('ddo_profile')}", flush=True)
            return

        with run.phase("load_vae"):
            vae = AutoencoderKL.from_pretrained(model, subfolder="vae", torch_dtype=vae_dtype, **weights).eval()
            if args.vae_tiling:
                vae.enable_tiling()
        with run.phase("attach_vae"):
            # DDO resolves the component policy; the host only passes explicit overrides.
            vae_route = "diffusers_group_offload" if args.vae_leaf_offload else "none" if args.vae_resident else None
            vae_result = attach(vae, "vae", route=vae_route)
            metrics["executed_controls"] = {
                "vae_offload": {
                    "diffusers_group_offload": "diffusers_leaf",
                    "dynamic_offload": "ddo_linear",
                    "none": "resident",
                }[vae_result.route],
                "vae_offload_use_stream": False,
                "vae_tiling": bool(vae.use_tiling),
                "vae_class": type(vae).__name__,
                "vae_dtype": str(vae_dtype).removeprefix("torch."),
            }
            metrics["vae_decode_route"] = metrics["executed_controls"]["vae_offload"]
            decode = pin_execution_device(StableDiffusionXLDecodeStep().init_pipeline(), device)
            decode.update_components(vae=vae)
        with vae_result.cleanup_on_error() if vae_result is not None else nullcontext(), run.phase("decode"):
            # Weights may stay on CPU; send the latent to the execution device explicitly.
            image = decode(latents=latent.to(device=device, dtype=vae_dtype), output="images")[0]
            # Native postprocessing already materializes a CPU image.
            del latent
        with run.phase("collect_vae"):
            run.report(vae_result.metrics_snapshot(), "vae")
        with run.phase("cleanup_vae"):
            remove_dynamic_offload(vae)
            del decode, vae, vae_result
            flush()
        with run.phase("save_image"):
            args.output_dir.mkdir(parents=True, exist_ok=True)
            image.save(args.output_dir / "image.png")
            del image


if __name__ == "__main__":
    main()
