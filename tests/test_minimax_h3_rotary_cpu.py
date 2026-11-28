"""MiniMax-H3 RoPE without torch.cat is bitwise identical to the original helper (CPU only; Refs #15401)."""

import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "modular_diffusers" / "custom_blocks" / "minimax_h3"

pytestmark = pytest.mark.skipif(not (BLOCKS / "modular_config.json").is_file(),
                                reason="the ignored minimax_h3 custom-block clone is not present")


@pytest.fixture
def transformer_module(monkeypatch):
    import torch
    from diffusers import ModularPipelineBlocks

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("CPU tests must not initialize CUDA"))
    ModularPipelineBlocks.from_pretrained(str(BLOCKS), trust_remote_code=True)
    return importlib.import_module("diffusers_modules.local.transformer_minimax_h3")


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16", "float16"])
@pytest.mark.parametrize("head_dim,rope_freq_dim", [(128, 16), (16, 2), (8, 1)])
def test_helper_matches_the_concatenating_helper_bitwise(transformer_module, dtype_name, head_dim, rope_freq_dim):
    import torch

    dtype = getattr(torch, dtype_name)
    rope = transformer_module.MiniMaxH3RotaryPosEmbed(rope_freq_dim=rope_freq_dim)
    torch.manual_seed(head_dim)
    positions = torch.randint(0, 64, (37, 3))
    cos, sin = rope(positions)
    hidden_states = (torch.randn(1, 37, 3, head_dim) * 4).to(dtype)
    expected = transformer_module._apply_rotary_emb(hidden_states, cos, sin)
    observed = transformer_module._apply_rotary_emb_without_concat(hidden_states, cos, sin)
    assert observed.dtype == expected.dtype and observed.shape == expected.shape and observed.is_contiguous()
    assert torch.equal(observed, expected)
    owned = hidden_states.clone()
    rotated = transformer_module._apply_rotary_emb_in_place(owned, cos, sin)
    assert rotated is owned and torch.equal(rotated, expected)


def test_model_output_is_bitwise_identical_and_the_option_resets(transformer_module):
    import torch

    from tests.test_minimax_h3_adaln_free_load_cpu import packed_inputs, tiny_original

    for dtype in (torch.float32, torch.bfloat16):
        model = tiny_original(transformer_module).to(dtype)
        timestep = torch.tensor([0.25, 0.75])
        with torch.no_grad():
            expected = model(**packed_inputs(timestep))
            model.set_rotary_without_concat()
            observed = model(**packed_inputs(timestep))
        processors = [m.processor for m in model.modules() if isinstance(m, transformer_module.MiniMaxH3Attention)]
        assert processors and all(p.rotary_without_concat for p in processors)
        assert all(torch.equal(a, b) for a, b in zip(expected, observed))  # in place, gradients disabled
        with torch.enable_grad():
            with_grad = model(**packed_inputs(timestep))  # out-of-place helper
        assert all(torch.equal(a, b.detach()) for a, b in zip(expected, with_grad))
        model.set_rotary_without_concat(False)
        assert all("rotary_without_concat" not in p.__dict__ for p in processors)
    with pytest.raises(ValueError):
        model.set_rotary_without_concat(1)
