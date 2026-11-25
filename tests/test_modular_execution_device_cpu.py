"""Pinning the execution device on one ModularPipeline instance only."""

import pytest
import torch


@pytest.fixture(autouse=True)
def forbid_cuda_initialization(monkeypatch):
    def refuse_initialization(*args, **kwargs):
        raise AssertionError("CPU tests must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", refuse_initialization)


def test_pin_reports_the_given_device_on_one_instance_only():
    from diffusers.modular_pipelines.stable_diffusion_xl.decoders import StableDiffusionXLDecodeStep

    from scripts.helpers.modular_execution_device import pin_execution_device

    pinned = StableDiffusionXLDecodeStep().init_pipeline()
    other = StableDiffusionXLDecodeStep().init_pipeline()
    base = type(pinned)
    assert pin_execution_device(pinned, "cuda:0") is pinned
    # Reading the pinned device does not touch CUDA.
    assert pinned._execution_device == torch.device("cuda:0")
    assert isinstance(pinned, base) and type(other) is base
    assert other._execution_device == torch.device("cpu")
    # Pinning again replaces the device instead of stacking subclasses.
    pin_execution_device(pinned, "cpu")
    assert pinned._execution_device == torch.device("cpu") and type(pinned).__mro__[1] is base


def test_pin_overrides_the_first_parameter_fallback():
    """Without hooks Diffusers falls back to the first parameter's device (CPU for streamed weights)."""
    from diffusers import AutoencoderKL
    from diffusers.modular_pipelines.stable_diffusion_xl.decoders import StableDiffusionXLDecodeStep

    from scripts.helpers.modular_execution_device import pin_execution_device

    vae = AutoencoderKL(block_out_channels=(8,), norm_num_groups=8, latent_channels=4,
                        down_block_types=("DownEncoderBlock2D",), up_block_types=("UpDecoderBlock2D",))
    pipeline = StableDiffusionXLDecodeStep().init_pipeline()
    pipeline.update_components(vae=vae)
    assert pipeline._execution_device == torch.device("cpu")
    pin_execution_device(pipeline, "meta")
    assert pipeline._execution_device == torch.device("meta")


@pytest.mark.parametrize("name", ["run_diffusers_leaf.py", "run_dynamic_modular.py"])
def test_sdxl_runners_pin_every_sub_pipeline(name):
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "scripts/sdxl" / name).read_text(encoding="utf-8")
    assert source.count("pin_execution_device(") == 4
    assert source.count(".init_pipeline()") == 4
