"""Phase-staged SDXL text-to-image runner with the native DDO VMM Fast runtime.

Runs the official Stable Diffusion XL Modular blocks stage by stage, like the
other SDXL runners. The UNet is loaded with DDO's weight-aware loader, which
associates its checkpoint slices, and attached on ``vmm_fast_runtime`` with
native whole-component ownership: the native arena owns every UNet parameter,
dense convolutions included, so nothing is left on the CPU outside the
streamed weights. This needs checkpoint files stored in the compute dtype,
such as the default BF16 repository. Like the other native VMM runners, both
text encoders default to native component ownership through the same loader
(``--no-text-encoder-native-vmm`` selects official leaf offload), each under an
encoder-only ceiling. ``--vae-vmm-offload`` gives the VAE native component
ownership under its own ceiling; otherwise the VAE is resident.

``--ddo-profile NAME`` (or ``auto``) selects a VMM residency profile for the
UNet; ``--build-ddo-profile`` measures it with a short denoise and stops before
decoding. The allocator bootstrap runs before any CUDA-owning import.
"""

import argparse
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.helpers.pytorch_allocator import configure_pytorch_allocator

configure_pytorch_allocator()

# Allocator bootstrap remains before Torch, DDO or CUDA-owning imports.
from ddo_vmm_bootstrap import ensure_vmm_fast_process, vmm_fast_requested

if not any(flag in sys.argv[1:] for flag in ("--help", "-h")) and vmm_fast_requested(default_backend="vmm"):
    ensure_vmm_fast_process()


from scripts.helpers.runner_logging import configure_runner_logging

configure_runner_logging()

from scripts.helpers.runner_controls import apply_execution_backing_reclaim, parse_common_arguments
from scripts.helpers.text_encoder_route import (add_text_encoder_arguments, native_text_encoder_config,
                                                resolve_text_encoder_route)
from scripts.helpers.vmm_profile import BUILD_STEPS as VMM_PROFILE_BUILD_STEPS
from scripts.helpers.vmm_profile import add_vmm_profile_arguments, resolve_vmm_profile, workload_profile_name

# BF16 copy of stabilityai/stable-diffusion-xl-base-1.0 (exact cast of the float32 release).
MODEL_PATH = "elismasilva/stable-diffusion-xl-bf16"
NEGATIVE_PROMPT = "blurry, low quality, deformed, distorted, artifacts, watermark, text"
# Options that change the UNet activation peak (VMM profile name digest).
SDXL_ACTIVATION_OPTIONS = ("dtype", "guidance_scale")


def parse_args(argv=None):
    from diffusers_dynamic_offloader import add_dynamic_offload_arguments

    from scripts.helpers.runner_reporting import add_reporting_arguments

    parser = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    add_dynamic_offload_arguments(parser)
    parser.set_defaults(ddo_backend="vmm")
    add_reporting_arguments(parser)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--model-variant", default=None, type=lambda value: None if value in ("", "none") else value,
                        help="Checkpoint file variant; 'none' selects the default (non-variant) weight files.")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16",
                        help="Compute dtype; the native route needs checkpoint files stored in this dtype.")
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
    parser.add_argument("--vae-vmm-offload", action="store_true",
                        help="Native component ownership for the VAE, under its own ceiling.")
    parser.add_argument("--vae-vmm-resident-weight-budget-gb", type=float,
                        help="VAE-only native weight ceiling, independent of the UNet; required with --vae-vmm-offload.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/sdxl_base_vmm")
    add_text_encoder_arguments(parser)
    add_vmm_profile_arguments(parser)
    args = parse_common_arguments(parser, argv, canonical_native=True, workload_profiles=True)
    if args.ddo_backend != "vmm" or args.ddo_preset != "auto":
        parser.error("This runner runs native VMM Fast only: --ddo-backend vmm --ddo-preset auto")
    resolve_text_encoder_route(parser, args, native_default=True)
    budget = args.vae_vmm_resident_weight_budget_gb
    if args.vae_vmm_offload:
        if budget is None or not math.isfinite(budget) or budget <= 0:
            parser.error("--vae-vmm-offload requires a finite positive --vae-vmm-resident-weight-budget-gb")
        if args.dtype == "float16":
            # The float16 SDXL VAE decodes in float32, which its stored files are not.
            parser.error("--vae-vmm-offload needs VAE files stored in the compute dtype: use --dtype bfloat16")
    elif budget is not None:
        parser.error("--vae-vmm-resident-weight-budget-gb requires --vae-vmm-offload")
    resolve_vmm_profile(parser, args, workload_profile_name(
        "sdxl", f"{args.width}x{args.height}", args, SDXL_ACTIVATION_OPTIONS))
    if args.negative_prompt in ("", "none"):
        args.negative_prompt = None
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.width % 8 or args.height % 8:
        parser.error("--width and --height must be multiples of 8")
    return args


def unet_vmm_config(config, device):
    """Native whole-component ownership for the UNet, on top of the vmm/auto route."""
    return replace(config, execution_device=device, offload_device="cpu", vmm_native_transport=True,
                   vmm_component_tensor_ownership=True, vmm_execution_auxiliary_ownership=False,
                   vmm_module_pattern=".*")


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
    from diffusers_dynamic_offloader import (
        enable_offload,
        from_pretrained_with_dynamic_offload,
        remove_dynamic_offload,
        resolve_dynamic_offload_backend,
    )
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    from scripts.helpers.inference_utils import flush
    from scripts.helpers.modular_execution_device import pin_execution_device
    from scripts.helpers.modular_progress import observe_denoise_steps
    from scripts.helpers.runner_reporting import RunnerReporting

    model = args.model_path
    loading = {"local_files_only": args.local_files_only}
    weights = {**loading, "variant": args.model_variant}
    device, dtype = "cuda:0", getattr(torch, args.dtype)
    route = resolve_dynamic_offload_backend(args.ddo_backend, args.ddo_preset)
    config = unet_vmm_config(apply_execution_backing_reclaim(route.build_config_from_args(args), args), device)
    metrics = {
        "runner": Path(__file__).stem,
        "variant": "base",
        "model": model,
        "model_variant": args.model_variant,
        "modular_blocks": {
            "source": "diffusers.modular_pipelines.stable_diffusion_xl",
            "diffusers_version": diffusers.__version__,
        },
        "backend": route.backend,
        "preset": route.effective_preset,
        "unet_vmm_ownership": "component",
        "text_encoder_route_requested": "native" if args.text_encoder_native_vmm else "diffusers_leaf",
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

    encoder_config = (native_text_encoder_config(config, args.text_encoder_vmm_resident_weight_budget_gb)
                      if args.text_encoder_native_vmm else None)
    vae_vmm_config = (native_text_encoder_config(config, args.vae_vmm_resident_weight_budget_gb)
                      if args.vae_vmm_offload else None)

    def load_encoder(model_class, subfolder):
        if encoder_config is None:
            return model_class.from_pretrained(model, subfolder=subfolder, torch_dtype=dtype, **weights).eval()
        # DDO's weight-aware loader associates checkpoint slices for native ownership.
        loaded = from_pretrained_with_dynamic_offload(
            model, model_loader=model_class, subfolder=subfolder, torch_dtype=dtype, low_cpu_mem_usage=True,
            dynamic_offload_config=encoder_config, apply_dynamic=False, **weights)
        run.report(loaded.inspect_vmm_component(component=subfolder), f"{subfolder}_preflight")
        return loaded.module.eval()

    def attach_encoder(module, component):
        if encoder_config is not None:
            return enable_offload(module, component=component, config=encoder_config, route="dynamic_offload",
                                  execution_device=device, use_environment=False,
                                  record_event=run.tracker.record_event)
        # Official Diffusers leaf offload through DDO; streamed, no linear runtime.
        return enable_offload(module, component=component, preset="diffusers_leaf_offload_compat",
                              group_offload=True, dynamic_offload=False, offload_type="leaf_level",
                              execution_device=device, use_environment=False,
                              record_event=run.tracker.record_event)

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
            text_encoder = load_encoder(CLIPTextModel, "text_encoder")
            text_encoder_2 = load_encoder(CLIPTextModelWithProjection, "text_encoder_2")
            tokenizer = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer", **loading)
            tokenizer_2 = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer_2", **loading)
        with run.phase("attach_text_encoder"):
            text_result = attach_encoder(text_encoder, "text_encoder")
            text_result_2 = attach_encoder(text_encoder_2, "text_encoder_2")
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
            # DDO's weight-aware loader associates checkpoint slices for native ownership.
            loaded = from_pretrained_with_dynamic_offload(
                model, model_loader=UNet2DConditionModel, subfolder="unet", torch_dtype=dtype,
                low_cpu_mem_usage=True, dynamic_offload_config=config, apply_dynamic=False, **weights,
            )
            unet = loaded.module.eval()
            run.report(loaded.inspect_vmm_component(component="unet"), "unet_preflight")
            del loaded
            scheduler = EulerDiscreteScheduler.from_pretrained(model, subfolder="scheduler", **loading)
        with run.phase("attach_unet"):
            result = enable_offload(
                unet,
                component="unet",
                config=config,
                route="dynamic_offload",
                execution_device=device,
                use_environment=False,
                record_event=run.tracker.record_event,
                **({"profile_name": args.ddo_profile, "build_profile": args.build_ddo_profile}
                   if args.ddo_profile else {}),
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
                    # A profile build measures a short denoise.
                    num_inference_steps=(min(args.steps, VMM_PROFILE_BUILD_STEPS)
                                         if args.build_ddo_profile else args.steps),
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
                with timer, result.profile_run() as profile_report:
                    # CPU readback is the completion boundary; no per-step waits.
                    latent = denoise(state=prepared, output="latents").cpu()
                if args.ddo_profile:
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
            # The VMM residency profile is saved; decode would not change it.
            metrics["operation"] = "vmm_residency_profile_build"
            print(f"VMM residency profile build complete: {metrics.get('ddo_profile')}", flush=True)
            return

        with run.phase("load_vae"):
            if vae_vmm_config is None:
                vae = AutoencoderKL.from_pretrained(model, subfolder="vae", torch_dtype=vae_dtype, **weights).eval()
            else:
                vae_loaded = from_pretrained_with_dynamic_offload(
                    model, model_loader=AutoencoderKL, subfolder="vae", torch_dtype=vae_dtype,
                    low_cpu_mem_usage=True, dynamic_offload_config=vae_vmm_config, apply_dynamic=False, **weights)
                run.report(vae_loaded.inspect_vmm_component(component="vae"), "vae_preflight")
                vae = vae_loaded.module.eval()
                del vae_loaded
            if args.vae_tiling:
                vae.enable_tiling()
        with run.phase("attach_vae"):
            if vae_vmm_config is None:
                vae_result = enable_offload(vae, component="vae", route="none", execution_device=device,
                                            use_environment=False, record_event=run.tracker.record_event)
            else:
                vae_result = enable_offload(vae, component="vae", config=vae_vmm_config, route="dynamic_offload",
                                            execution_device=device, use_environment=False,
                                            record_event=run.tracker.record_event)
            vae_route = "dynamic_offload" if vae_vmm_config is not None else "resident"
            metrics["vae_decode_route"] = vae_route
            metrics["executed_controls"] = {
                "vae_offload": vae_route,
                "vae_offload_use_stream": False,
                "vae_tiling": bool(vae.use_tiling),
                "vae_class": type(vae).__name__,
                "vae_dtype": str(vae_dtype).removeprefix("torch."),
            }
            decode = pin_execution_device(StableDiffusionXLDecodeStep().init_pipeline(), device)
            decode.update_components(vae=vae)
        with vae_result.cleanup_on_error(), run.phase("decode"):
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
