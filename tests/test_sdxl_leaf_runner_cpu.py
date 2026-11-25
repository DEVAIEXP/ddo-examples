"""The SDXL Leaf control stages the official Modular blocks with official Diffusers offload."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LEAF = ROOT / "scripts/sdxl/run_diffusers_leaf.py"
STAGED_PHASES = [
    "metadata", "load_text_encoder", "attach_text_encoder", "encode", "cleanup_text_encoder",
    "purge_before_unet", "load_unet", "attach_unet", "prepare", "denoise",
    "cleanup_unet", "load_vae", "attach_vae", "decode", "cleanup_vae", "save_image",
]


@pytest.fixture(autouse=True)
def forbid_cuda_initialization(monkeypatch):
    import torch

    def refuse_initialization(*args, **kwargs):
        raise AssertionError("SDXL CPU tests must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", refuse_initialization)


def phases(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "phase"
             and node.args and isinstance(node.args[0], ast.Constant)]
    return [node.args[0].value for node in sorted(calls, key=lambda node: (node.lineno, node.col_offset))], tree


def test_leaf_control_measures_every_component_phase_in_order():
    names, _ = phases(LEAF)
    assert names == STAGED_PHASES


def test_leaf_control_uses_official_blocks_and_offload_without_ddo_runtime():
    source = LEAF.read_text(encoding="utf-8")
    _, tree = phases(LEAF)
    calls = {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert "apply_group_offloading" in calls
    # Text encoders and UNet attach through one switch: leaf, or fully on the GPU.
    assert "attach_stage_component(text_encoder)" in source and "attach_stage_component(unet)" in source
    assert '"official_diffusers_leaf" if args.leaf_offload else "resident"' in source
    assert not calls & {"enable_offload", "remove_dynamic_offload", "from_pretrained_with_dynamic_offload",
                        "load_custom_blocks"}
    # The conventional pipeline and the full Modular auto pipeline are never built.
    for forbidden in ("StableDiffusionXLPipeline", "StableDiffusionXLAutoBlocks", "ModularPipeline.from_pretrained",
                      "trust_remote_code"):
        assert forbidden not in source
    assert "from diffusers.modular_pipelines.stable_diffusion_xl" in source
    for step in ("StableDiffusionXLTextEncoderStep", "StableDiffusionXLDecodeStep"):
        assert f"{step}().init_pipeline()" in source
    assert "observe_denoise_steps(StableDiffusionXLDenoiseStep(), on_step).init_pipeline()" in source


def test_leaf_control_releases_intermediates_between_stages():
    source = LEAF.read_text(encoding="utf-8")
    assert "value.cpu() if isinstance(value, torch.Tensor)" in source
    assert "del text_encoder, text_encoder_2, tokenizer, tokenizer_2, prompt_pipe" in source
    assert "del encoded, conditioning, prepare, prepare_blocks" in source
    # Stage outputs kept on CPU must reach the execution device explicitly.
    assert "value.to(device) if isinstance(value, torch.Tensor)" in source
    assert "del unet, prepared, denoise, scheduler, guider, timer, on_step" in source
    assert "del decode, vae" in source
    assert source.count("flush()") == 3


def test_parser_defaults_and_rejected_controls():
    from scripts.sdxl.run_diffusers_leaf import MODEL_PATH, parse_args

    args = parse_args([])
    assert (args.model_path, args.model_variant, args.dtype) == (MODEL_PATH, None, "bfloat16")
    assert MODEL_PATH == "elismasilva/stable-diffusion-xl-bf16"
    assert (args.width, args.height, args.steps, args.guidance_scale, args.seed) == (1024, 1024, 30, 7.5, 42)
    assert args.purge_before_transformer is None and args.memory_monitor == "rss"
    assert not (args.vae_leaf_offload or args.vae_tiling or args.no_stream_offload)
    assert args.leaf_offload and not parse_args(["--no-leaf-offload"]).leaf_offload
    for argv in (["--steps", "0"], ["--width", "1020"], ["--purge-after-text-encoder"],
                 ["--ddo-backend", "vmm"], ["--custom-blocks", "x"], ["--no-leaf-offload", "--no-stream-offload"]):
        with pytest.raises(SystemExit):
            parse_args(argv)


def test_progress_observation_shadows_only_the_given_instance():
    from diffusers.modular_pipelines.stable_diffusion_xl.denoise import StableDiffusionXLDenoiseStep

    from scripts.helpers.modular_progress import observe_denoise_steps

    marks = []
    observed = observe_denoise_steps(StableDiffusionXLDenoiseStep(), lambda: marks.append(1))
    with observed.progress_bar(total=3) as bar:
        for _ in range(3):
            bar.update()
    assert len(marks) == 3
    assert "progress_bar" in vars(observed)
    assert "progress_bar" not in vars(StableDiffusionXLDenoiseStep())


def tiny_components():
    """Random SDXL-shaped components small enough for CPU (no downloads)."""
    import torch
    from diffusers import AutoencoderKL, EulerDiscreteScheduler, UNet2DConditionModel

    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64), layers_per_block=1, sample_size=8, in_channels=4, out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), attention_head_dim=(2, 4),
        use_linear_projection=True, addition_embed_type="text_time", addition_time_embed_dim=8,
        transformer_layers_per_block=(1, 1), projection_class_embeddings_input_dim=80, cross_attention_dim=64,
        norm_num_groups=8,
    ).eval()
    vae = AutoencoderKL(
        block_out_channels=(8, 16), in_channels=3, out_channels=3, latent_channels=4, norm_num_groups=8,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"), force_upcast=True,
    ).eval()
    scheduler = EulerDiscreteScheduler(beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012,
                                       timestep_spacing="leading", steps_offset=1)
    return unet, vae, scheduler


def test_official_blocks_chain_through_the_runner_stages_on_cpu():
    """Prepare, observed denoise and float32 decode exchange state as in the runner."""
    import torch
    from diffusers.guiders import ClassifierFreeGuidance
    from diffusers.modular_pipelines import SequentialPipelineBlocks
    from diffusers.modular_pipelines.stable_diffusion_xl.before_denoise import StableDiffusionXLInputStep
    from diffusers.modular_pipelines.stable_diffusion_xl.decoders import StableDiffusionXLDecodeStep
    from diffusers.modular_pipelines.stable_diffusion_xl.denoise import StableDiffusionXLDenoiseStep
    from diffusers.modular_pipelines.stable_diffusion_xl.modular_blocks_stable_diffusion_xl import (
        StableDiffusionXLBeforeDenoiseStep,
    )

    from scripts.helpers.modular_progress import observe_denoise_steps

    unet, vae, scheduler = tiny_components()
    guider = ClassifierFreeGuidance(guidance_scale=5.0)
    # Encoder outputs as the encode phase leaves them: CPU tensors only.
    encoded = {
        "prompt_embeds": torch.randn(1, 77, 64), "negative_prompt_embeds": torch.zeros(1, 77, 64),
        "pooled_prompt_embeds": torch.randn(1, 32), "negative_pooled_prompt_embeds": torch.zeros(1, 32),
    }
    prepare = SequentialPipelineBlocks.from_blocks_dict(
        {"input": StableDiffusionXLInputStep(), "before_denoise": StableDiffusionXLBeforeDenoiseStep()}
    ).init_pipeline()
    prepare.update_components(unet=unet, scheduler=scheduler, guider=guider)
    prepared = prepare(**encoded, height=64, width=64, num_inference_steps=2,
                       generator=torch.Generator().manual_seed(0))
    assert prepared.get("num_inference_steps") == 2
    assert list(prepared.get("latents").shape) == [1, 4, 8, 8]

    marks = []
    denoise = observe_denoise_steps(StableDiffusionXLDenoiseStep(), lambda: marks.append(1)).init_pipeline()
    denoise.update_components(unet=unet, scheduler=scheduler, guider=guider)
    latent = denoise(state=prepared, output="latents").cpu()
    assert len(marks) == 2 and torch.isfinite(latent).all()

    decode = StableDiffusionXLDecodeStep().init_pipeline()
    decode.update_components(vae=vae)
    image = decode(latents=latent.to(dtype=torch.float32), output="images")[0]
    assert vae.dtype == torch.float32 and image.size == (16, 16)


def test_record_stream_is_opt_in_and_follows_streaming():
    from scripts.sdxl.run_diffusers_leaf import parse_args

    # Same default as the other lab Leaf controls: streamed transfers, no record_stream.
    assert parse_args([]).record_stream is False
    assert parse_args(["--record-stream"]).record_stream is True
    # Diffusers accepts record_stream only with streamed transfers.
    assert parse_args(["--record-stream", "--no-stream-offload"]).record_stream is False
    source = LEAF.read_text(encoding="utf-8")
    assert '"record_stream": args.record_stream,' in source
