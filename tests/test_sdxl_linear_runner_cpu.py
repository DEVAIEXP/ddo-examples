"""The SDXL linear runner stages the official Modular blocks through DDO's public API."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LINEAR = ROOT / "scripts/sdxl/run_dynamic_modular.py"
LEAF = ROOT / "scripts/sdxl/run_diffusers_leaf.py"
STAGED_PHASES = [
    "metadata", "load_text_encoder", "attach_text_encoder", "encode", "cleanup_text_encoder",
    "purge_before_unet", "load_unet", "attach_unet", "prepare", "denoise", "collect_unet",
    "cleanup_unet", "load_vae", "attach_vae", "decode", "collect_vae", "cleanup_vae", "save_image",
]


@pytest.fixture(autouse=True)
def forbid_cuda_initialization(monkeypatch):
    import torch

    def refuse_initialization(*args, **kwargs):
        raise AssertionError("SDXL CPU tests must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", refuse_initialization)


def phase_names(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "phase"
             and node.args and isinstance(node.args[0], ast.Constant)]
    # Source order, not breadth-first order: some phases are nested in error boundaries.
    return [node.args[0].value for node in sorted(calls, key=lambda node: (node.lineno, node.col_offset))]


def test_linear_runner_measures_every_component_phase_in_order():
    assert phase_names(LINEAR) == STAGED_PHASES
    # Shared stage phases match the Leaf control; DDO adds only its collection phases.
    shared = [name for name in STAGED_PHASES if not name.startswith("collect_")]
    assert phase_names(LEAF) == shared


def test_linear_runner_uses_official_blocks_ddo_loader_and_public_api_only():
    source = LINEAR.read_text(encoding="utf-8")
    assert "from_pretrained_with_dynamic_offload(" in source and "apply_dynamic=False" in source
    assert "model_loader=UNet2DConditionModel" in source
    for forbidden in ("apply_group_offloading", "StableDiffusionXLPipeline", "StableDiffusionXLAutoBlocks",
                      "trust_remote_code", "planner_decisions", "load_custom_blocks"):
        assert forbidden not in source
    assert "observe_denoise_steps(StableDiffusionXLDenoiseStep(), on_step).init_pipeline()" in source
    assert source.count("flush()") == 3


def test_parser_defaults_and_rejected_controls():
    from scripts.sdxl.run_dynamic_modular import parse_args

    args = parse_args([])
    assert args.ddo_preset == "auto"
    assert (args.width, args.height, args.steps, args.guidance_scale, args.seed) == (1024, 1024, 30, 7.5, 42)
    assert not (args.vae_tiling or args.vae_leaf_offload or args.vae_resident)
    # The convolution experiments are recorded results, not public controls.
    for argv in (["--unet-convolutions", "streamed"], ["--unet-residency", "zero"],
                 ["--vae-resident", "--vae-leaf-offload"], ["--ddo-preset", "nvme_baseline"],
                 ["--ddo-backend", "vmm"], ["--steps", "0"], ["--custom-blocks", "x"]):
        with pytest.raises(SystemExit):
            parse_args(argv)


def test_linear_presets_keep_unet_convolutions_resident():
    from scripts.sdxl.run_dynamic_modular import parse_args, unet_offload_options

    args = parse_args(["--ddo-preset", "one_shot_fast"])
    assert unet_offload_options(args) == {"resident_unmanaged_parameters": True}


def test_default_route_attaches_a_tiny_unet_on_cpu():
    """The public option set builds a valid DDO attachment; devices are CPU, so no placement claim."""
    import torch
    from diffusers import UNet2DConditionModel
    from diffusers_dynamic_offloader import enable_offload, remove_dynamic_offload

    from scripts.sdxl.run_dynamic_modular import parse_args, unet_offload_options

    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64), layers_per_block=1, sample_size=8, in_channels=4, out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), attention_head_dim=(2, 4),
        use_linear_projection=True, addition_embed_type="text_time", addition_time_embed_dim=8,
        transformer_layers_per_block=(1, 1), projection_class_embeddings_input_dim=80, cross_attention_dim=64,
        norm_num_groups=8,
    ).eval()
    result = enable_offload(unet, component="unet", execution_device="cpu", use_environment=False,
                            **unet_offload_options(parse_args([])))
    decisions = result.hook.state.planner_decisions
    assert "unmanaged_large_tensor_count" in decisions
    with torch.inference_mode():
        output = unet(torch.randn(1, 4, 8, 8), 10, encoder_hidden_states=torch.randn(1, 77, 64),
                      added_cond_kwargs={"text_embeds": torch.randn(1, 32), "time_ids": torch.randn(1, 6)}).sample
    assert torch.isfinite(output).all()
    remove_dynamic_offload(unet)


@pytest.mark.parametrize("path", [LINEAR, LEAF], ids=lambda path: path.name)
def test_runners_refuse_vae_tiling_that_would_not_apply(path):
    """AutoencoderKL tiles only outputs larger than its sample size; a no-op request is refused."""
    source = path.read_text(encoding="utf-8")
    assert 'tile_size = vae_config.get("sample_size")' in source
    assert "if args.vae_tiling and max(args.width, args.height) <= tile_size:" in source
    # The check runs in the metadata phase, before any weights load.
    assert source.index("tile_size = vae_config") < source.index('run.phase("load_text_encoder")')


@pytest.mark.parametrize("path", [LINEAR, LEAF], ids=lambda path: path.name)
def test_dtype_control_and_vae_upcast_rule(path):
    import importlib

    module = importlib.import_module("scripts.sdxl." + path.stem)
    assert module.parse_args([]).dtype == "bfloat16"
    assert module.parse_args(["--dtype", "float16"]).dtype == "float16"
    assert module.parse_args(["--dtype", "bfloat16"]).dtype == "bfloat16"
    with pytest.raises(SystemExit):
        module.parse_args(["--dtype", "float32"])
    source = path.read_text(encoding="utf-8")
    # Only float16 needs the float32 VAE; bfloat16 decodes in its own dtype.
    assert 'vae_dtype = torch.float32 if dtype == torch.float16 and vae_config.get("force_upcast") else dtype' in source


def test_official_decode_runs_in_bfloat16_without_upcast():
    import torch
    from diffusers import AutoencoderKL
    from diffusers.modular_pipelines.stable_diffusion_xl.decoders import StableDiffusionXLDecodeStep

    vae = AutoencoderKL(
        block_out_channels=(8, 16), in_channels=3, out_channels=3, latent_channels=4, norm_num_groups=8,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"), force_upcast=True,
    ).eval().to(torch.bfloat16)
    decode = StableDiffusionXLDecodeStep().init_pipeline()
    decode.update_components(vae=vae)
    image = decode(latents=torch.randn(1, 4, 8, 8, dtype=torch.bfloat16), output="images")[0]
    assert vae.dtype == torch.bfloat16 and image.size == (16, 16)


@pytest.mark.parametrize("path", [LINEAR, LEAF], ids=lambda path: path.name)
def test_model_variant_none_selects_default_weights(path):
    import importlib

    module = importlib.import_module("scripts.sdxl." + path.stem)
    assert module.parse_args([]).model_variant is None
    assert module.parse_args(["--model-variant", "fp16"]).model_variant == "fp16"
    # PowerShell 5.1 drops empty native arguments, so "none" is the portable spelling.
    assert module.parse_args(["--model-variant", "none"]).model_variant is None
    assert module.parse_args(["--model-variant="]).model_variant is None


@pytest.mark.parametrize("path", [LINEAR, LEAF], ids=lambda path: path.name)
def test_cpu_conditioning_is_sent_to_the_execution_device_before_prepare(path):
    """Without hooks (resident) or with DDO linear, nothing else moves CPU stage outputs."""
    source = path.read_text(encoding="utf-8")
    conditioning = source.index("conditioning = {key: value.to(device)")
    assert conditioning < source.index("**conditioning,") < source.index('run.phase("denoise")')
    assert "**encoded," not in source


@pytest.mark.parametrize("path", [LINEAR, LEAF], ids=lambda path: path.name)
def test_default_negative_prompt_and_explicit_none(path):
    import importlib

    module = importlib.import_module("scripts.sdxl." + path.stem)
    assert module.parse_args([]).negative_prompt == module.NEGATIVE_PROMPT
    assert module.parse_args(["--negative-prompt", "none"]).negative_prompt is None
    assert module.parse_args(["--negative-prompt", "ugly"]).negative_prompt == "ugly"


@pytest.mark.parametrize("preset", ["off", "diffusers_offload_compat", "diffusers_leaf_offload_compat"])
def test_compat_and_resident_presets_use_the_ddo_route(preset):
    from scripts.sdxl.run_dynamic_modular import parse_args, unet_offload_options

    args = parse_args(["--ddo-preset", preset])
    assert unet_offload_options(args) == {}


def test_off_preset_result_supports_the_runner_lifecycle_on_cpu():
    """The resident route has no DDO hook but must support every call the runner makes."""
    import torch
    from diffusers_dynamic_offloader import enable_offload, remove_dynamic_offload

    module = torch.nn.Sequential(torch.nn.Linear(4, 4)).eval()
    result = enable_offload(module, component="unet", preset="off", execution_device="cpu", use_environment=False)
    assert result.route == "none"
    timer = result.execution_timer(enabled=False)
    with result.cleanup_on_error(), result.profile_run() as report, timer:
        module(torch.randn(1, 4))
    assert report is None
    result.metrics_snapshot(collect_completed=True, execution_timing=None)
    remove_dynamic_offload(module)


def test_capacity_profile_options_and_calibration_stop():
    from scripts.sdxl.run_dynamic_modular import parse_args, unet_offload_options

    args = parse_args(["--ddo-profile", "sdxl-bf16-1024", "--build-ddo-profile"])
    assert unet_offload_options(args) == {"resident_unmanaged_parameters": True, "resident_module_budget_gb": 0.0}
    assert (args.ddo_profile, args.build_ddo_profile) == ("sdxl-bf16-1024", True)
    source = LINEAR.read_text(encoding="utf-8")
    # Calibration returns after the UNet is released and before the VAE loads.
    stop = source.index('metrics["operation"] = "capacity_profile_calibration"')
    assert source.index('run.phase("cleanup_unet")') < stop < source.index('run.phase("load_vae")')



@pytest.mark.parametrize("preset,text_route,unet_route", [
    ("one_shot_fast", "diffusers_group_offload", "dynamic_offload"),
    ("diffusers_leaf_offload_compat", "diffusers_group_offload", "diffusers_group_offload"),
    ("off", "none", "none"),
])
def test_both_text_encoders_and_the_unet_take_the_preset_family_routes(preset, text_route, unet_route):
    """SDXL names (text_encoder_2, unet) resolve through DDO's name-family policies."""
    import torch
    from diffusers_dynamic_offloader import enable_offload

    from scripts.sdxl.run_dynamic_modular import offload_settings, parse_args, unet_offload_options

    args = parse_args(["--ddo-preset", preset])
    settings = offload_settings(args, "cpu")
    assert settings.component_policy_patterns and settings.effective_preset
    routes = {}
    for name, options in (("text_encoder", {}), ("text_encoder_2", {}), ("unet", unet_offload_options(args))):
        module = torch.nn.Sequential(torch.nn.Linear(4, 4)).eval()
        result = enable_offload(module, settings=settings, component=name, execution_device="cpu",
                                use_environment=False, use_stream=False, record_stream=False, **options)
        routes[name] = result.route
    assert routes == {"text_encoder": text_route, "text_encoder_2": text_route, "unet": unet_route}
