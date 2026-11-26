"""Keeping finished MiniMax-H3 VAE decode chunks in host memory leaves the decoded video unchanged (CPU only).

On a CPU-only test the host and the device coincide, so this checks the chunk bookkeeping (padding, overlap
blending, tail cut, device of the result); the device-memory effect is measured in the GPU runs.
"""

import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "modular_diffusers" / "custom_blocks" / "minimax_h3"

pytestmark = pytest.mark.skipif(not (BLOCKS / "modular_config.json").is_file(),
                                reason="the ignored minimax_h3 custom-block clone is not present")


@pytest.fixture
def vae_module(monkeypatch):
    import torch
    from diffusers import ModularPipelineBlocks

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("CPU tests must not initialize CUDA"))
    ModularPipelineBlocks.from_pretrained(str(BLOCKS), trust_remote_code=True)
    return importlib.import_module("diffusers_modules.local.autoencoder_kl_minimax_h3")


def tiny_vae(module):
    import torch

    torch.manual_seed(0)
    return module.AutoencoderKLMiniMaxH3(
        latent_channels=4, block_out_channels=(8, 8, 8), layers_per_block=1,
        spatial_downsample_factors=(2, 1, 1), temporal_downsample_factors=(2, 2, 1), norm_num_groups=4,
        decoder_num_layers=1, decoder_num_attention_heads=2, decoder_attention_head_dim=8,
        latents_mean=(0.0,) * 4, latents_std=(1.0,) * 4,
    ).eval()


@pytest.mark.parametrize("latent_frames", [5, 12, 13])
def test_offloaded_chunks_decode_bitwise_identically(vae_module, latent_frames):
    import torch

    vae = tiny_vae(vae_module)
    z = torch.randn(1, 4, latent_frames, 4, 6)
    with torch.no_grad():
        expected = vae.decode(z, return_dict=False)[0]
        vae.enable_decoded_chunk_offload()
        offloaded = vae.decode(z, return_dict=False)[0]
    assert offloaded.device == expected.device
    assert offloaded.shape == expected.shape
    assert torch.equal(offloaded, expected)


def test_chunk_offload_is_off_by_default(vae_module):
    vae = tiny_vae(vae_module)
    assert vae.offload_decoded_chunks is False
    vae.enable_decoded_chunk_offload()
    assert vae.offload_decoded_chunks is True
    vae.enable_decoded_chunk_offload(False)
    assert vae.offload_decoded_chunks is False
