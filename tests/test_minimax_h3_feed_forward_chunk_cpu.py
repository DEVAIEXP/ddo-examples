"""MiniMax-H3 feed-forward row chunking keeps the transformer output (CPU only).

The GPU runs confirm bitwise equality of the generated MP4 on the target device; here the CPU BLAS is the judge.
"""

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


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 10_000])
def test_chunked_feed_forward_matches_the_whole_sequence(transformer_module, chunk_size):
    """bfloat16, the inference dtype, is bitwise equal on the CPU BLAS. float32 matrix products on fewer rows may
    take another CPU kernel (last-bit differences), the reason the GPU runs check the MP4 hash."""
    import torch

    from tests.test_minimax_h3_adaln_free_load_cpu import packed_inputs, tiny_original

    for dtype, exact in ((torch.bfloat16, True), (torch.float32, False)):
        model = tiny_original(transformer_module).to(dtype)
        timestep = torch.tensor([0.25, 0.75])
        with torch.no_grad():
            expected = model(**packed_inputs(timestep))
            model.set_feed_forward_chunk_size(chunk_size)
            observed = model(**packed_inputs(timestep))
        assert all(block.feed_forward_chunk_size == chunk_size for block in model.transformer_blocks)
        if exact:
            assert all(torch.equal(a, b) for a, b in zip(expected, observed))
        else:
            assert all(torch.allclose(a, b, rtol=1e-5, atol=1e-5) for a, b in zip(expected, observed))


@pytest.mark.parametrize("norm_chunk,ff_chunk", [(1, None), (5, None), (10_000, None), (3, 4)])
def test_chunked_normalization_is_bitwise_identical(transformer_module, norm_chunk, ff_chunk):
    """Norms and modulation are per-row elementwise work, so even float32 is bitwise equal on its own; combined with
    feed-forward chunking it matches that chunking alone."""
    import torch

    from tests.test_minimax_h3_adaln_free_load_cpu import packed_inputs, tiny_original

    for dtype in (torch.float32, torch.bfloat16):
        model = tiny_original(transformer_module).to(dtype)
        timestep = torch.tensor([0.25, 0.75])
        with torch.no_grad():
            model.set_feed_forward_chunk_size(ff_chunk)
            expected = model(**packed_inputs(timestep))
            model.set_normalization_chunk_size(norm_chunk)
            observed = model(**packed_inputs(timestep))
        assert all(block.normalization_chunk_size == norm_chunk for block in model.transformer_blocks)
        assert all(torch.equal(a, b) for a, b in zip(expected, observed))
        model.set_normalization_chunk_size(None)
        assert all("normalization_chunk_size" not in block.__dict__ for block in model.transformer_blocks)
        with pytest.raises(ValueError):
            model.set_normalization_chunk_size(0)


@pytest.mark.parametrize("ff_chunk,norm_chunk", [(None, None), (4, None), (None, 3), (4, 3)])
def test_inplace_residuals_are_bitwise_identical(transformer_module, ff_chunk, norm_chunk):
    """The in-place addition is the same elementwise addition, alone and with the row-chunking options."""
    import torch

    from tests.test_minimax_h3_adaln_free_load_cpu import packed_inputs, tiny_original

    for dtype in (torch.float32, torch.bfloat16):
        model = tiny_original(transformer_module).to(dtype)
        model.set_feed_forward_chunk_size(ff_chunk)
        model.set_normalization_chunk_size(norm_chunk)
        timestep = torch.tensor([0.25, 0.75])
        with torch.no_grad():
            expected = model(**packed_inputs(timestep))
            model.set_inplace_residuals()
            observed = model(**packed_inputs(timestep))
        assert all(block.inplace_residuals for block in model.transformer_blocks)
        assert all(torch.equal(a, b) for a, b in zip(expected, observed))


def test_inplace_residuals_write_the_block_input_only_without_gradients(transformer_module):
    import torch

    from tests.test_minimax_h3_adaln_free_load_cpu import tiny_original

    model = tiny_original(transformer_module)
    block = model.transformer_blocks[0]
    residual, update = torch.randn(1, 5, 4), torch.randn(1, 5, 4)
    before = residual.clone()
    model.set_inplace_residuals()
    with torch.no_grad():
        assert block._residual_add(residual, update) is residual
    assert torch.equal(residual, before + update)
    residual = before.clone()
    assert block._residual_add(residual, update) is not residual  # gradients enabled: out of place
    assert torch.equal(residual, before)
    with torch.no_grad():
        widened = block._residual_add(residual.to(torch.bfloat16), update)  # the sum would change the dtype
        assert widened.dtype == torch.float32
    model.set_inplace_residuals(False)
    with torch.no_grad():
        assert block._residual_add(residual, update) is not residual
    assert all("inplace_residuals" not in b.__dict__ for b in model.transformer_blocks)
    with pytest.raises(ValueError):
        model.set_inplace_residuals(1)


def test_chunking_is_opt_in_validated_and_resettable(transformer_module):
    import torch

    from tests.test_minimax_h3_adaln_free_load_cpu import packed_inputs, tiny_original

    model = tiny_original(transformer_module)
    assert all(block.feed_forward_chunk_size is None for block in model.transformer_blocks)
    for invalid in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            model.set_feed_forward_chunk_size(invalid)
    calls = []
    model.transformer_blocks[0].ff.register_forward_hook(lambda *a: calls.append(1))
    model.set_feed_forward_chunk_size(2)
    with torch.no_grad():
        model(**packed_inputs(torch.tensor([0.25, 0.75])))
    assert len(calls) > 1  # one feed-forward call per chunk
    model.set_feed_forward_chunk_size(None)
    calls.clear()
    with torch.no_grad():
        model(**packed_inputs(torch.tensor([0.25, 0.75])))
    assert len(calls) == 1
    assert all("feed_forward_chunk_size" not in block.__dict__ for block in model.transformer_blocks)
