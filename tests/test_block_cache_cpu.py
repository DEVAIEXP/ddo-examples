"""Local block_cache step-cache module (CPU only, model-agnostic plus a MiniMax-H3 tiny-model smoke test)."""

import importlib
from pathlib import Path

import pytest

from block_cache import BlockCachePolicy, apply_block_cache, parse_index_list, parse_spans

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "modular_diffusers" / "custom_blocks" / "minimax_h3"


@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("CPU tests must not initialize CUDA"))


def toy_model(num_blocks=5, in_place_block=None):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.linear = nn.Linear(8, 8)
            self.index = index
            self.calls = 0

        def forward(self, hidden_states, scale):
            self.calls += 1
            if self.index == in_place_block:
                hidden_states.add_(1.0)
                return hidden_states
            return hidden_states + scale * torch.tanh(self.linear(hidden_states))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(Block(i) for i in range(num_blocks))

        def forward(self, x, scale):
            for block in self.blocks:
                x = block(x, scale)
            return x

    torch.manual_seed(0)
    return Model().eval()


def run_blocks(model, x, scale, indices):
    for index in indices:
        x = model.blocks[index](x, scale)
    return x


def test_parsers_and_policy_validation():
    assert parse_index_list("6,8,10-12") == (6, 8, 10, 11, 12)
    assert parse_spans("7-11,13") == ((7, 11), (13, 13))
    for bad in ("", "3-1", "-2", "1,,2"):
        with pytest.raises(ValueError):
            parse_index_list(bad)
    policy = BlockCachePolicy(spans=((13, 13), (7, 11)), reuse_forwards=(8, 6, 6), name="demo")
    assert policy.spans == ((7, 11), (13, 13)) and policy.reuse_forwards == (6, 8)
    assert BlockCachePolicy.from_dict(policy.to_dict()) == policy
    with pytest.raises(ValueError):
        BlockCachePolicy(spans=((1, 3), (3, 4)), reuse_forwards=(1,))
    with pytest.raises(ValueError):
        BlockCachePolicy(spans=((1, 2),), reuse_forwards=(0,))
    with pytest.raises(ValueError):
        BlockCachePolicy(spans=((1, 2),), reuse_forwards=(1,), delta_dtype="int8")
    with pytest.raises(ValueError):
        policy.validate(13)
    with pytest.raises(ValueError):
        policy.validate(50, protected_blocks=(1, 9))
    policy.validate(50, protected_blocks=(1, 5))


@pytest.mark.parametrize("delta_dtype", ["float32", "same"])
def test_reuse_skips_the_span_and_adds_the_previous_update(delta_dtype):
    import torch

    model = toy_model()
    x0, x1, x2 = (torch.randn(2, 3, 8, generator=torch.Generator().manual_seed(s)) for s in range(3))
    with torch.no_grad():
        reference = [model(x0, 0.5), model(x1, 0.4), model(x2, 0.3)]
        expected_delta = run_blocks(model, run_blocks(model, x0, 0.5, [0]), 0.5, [1, 2, 3]) - run_blocks(
            model, x0, 0.5, [0])
        cache = apply_block_cache(model, model.blocks, BlockCachePolicy(
            spans=((1, 3),), reuse_forwards=(1,), delta_dtype=delta_dtype))
        calls_before = [block.calls for block in model.blocks]
        computed = model(x0, 0.5)
        reused = model(x1, 0.4)
        after = model(x2, 0.3)
    calls = [block.calls - before for block, before in zip(model.blocks, calls_before)]
    assert calls == [3, 2, 2, 2, 3]  # blocks 1-3 skipped on forward 1 only
    assert torch.equal(computed, reference[0]) and torch.equal(after, reference[2])
    with torch.no_grad():
        span_in = run_blocks(model, x1, 0.4, [0])
        expected = model.blocks[4](span_in + expected_delta, 0.4)
    torch.testing.assert_close(reused, expected, rtol=1e-6, atol=1e-6)
    assert not torch.equal(reused, reference[1])
    report = cache.report()
    assert report["skipped_block_calls"] == 3 and report["reuse_forwards_applied"] == [1]
    assert report["missing_delta"] == [] and report["forwards_seen"] == 3
    assert cache._delta == {}  # forward 2 computes and no later forward reuses: nothing is held
    cache.remove()
    assert all("forward" not in block.__dict__ for block in model.blocks)
    with torch.no_grad():
        assert torch.equal(model(x1, 0.4), reference[1])


def test_consecutive_reuse_keeps_the_update_and_a_shape_change_falls_back():
    import torch

    model = toy_model()
    cache = apply_block_cache(model, model.blocks, BlockCachePolicy(spans=((2, 2),), reuse_forwards=(1, 2, 3)))
    with torch.no_grad():
        model(torch.randn(1, 4, 8), 0.1)
        model(torch.randn(1, 4, 8), 0.1)
        model(torch.randn(1, 4, 8), 0.1)
        model(torch.randn(1, 5, 8), 0.1)  # different shape: computed, recorded as missing
    report = cache.report()
    assert report["reuse_forwards_applied"] == [1, 2] and report["skipped_block_calls"] == 2
    assert [entry["forward"] for entry in report["missing_delta"]] == [3]
    cache.remove()


def test_in_place_span_input_is_refused():
    import torch

    model = toy_model(in_place_block=2)
    cache = apply_block_cache(model, model.blocks, BlockCachePolicy(spans=((2, 3),), reuse_forwards=(1,)))
    with torch.no_grad(), pytest.raises(RuntimeError, match="in place"):
        model(torch.randn(1, 4, 8), 0.1)
    cache._span_input.clear()
    cache.remove()


def test_existing_instance_forward_is_restored():
    import torch

    model = toy_model()
    wrapped = model.blocks[1].forward
    model.blocks[1].forward = lambda hidden_states, scale: wrapped(hidden_states, scale)  # e.g. another hook
    marker = model.blocks[1].forward
    cache = apply_block_cache(model, model.blocks, BlockCachePolicy(spans=((1, 1),), reuse_forwards=(1,)))
    with torch.no_grad():
        model(torch.randn(1, 2, 8), 0.1)
    cache.remove()
    assert model.blocks[1].forward is marker


@pytest.mark.skipif(not (BLOCKS / "modular_config.json").is_file(),
                    reason="the ignored minimax_h3 custom-block clone is not present")
def test_minimax_h3_tiny_transformer_runs_with_a_cached_span():
    import torch
    from diffusers import ModularPipelineBlocks

    from tests.test_minimax_h3_adaln_free_load_cpu import packed_inputs, tiny_original

    ModularPipelineBlocks.from_pretrained(str(BLOCKS), trust_remote_code=True)
    module = importlib.import_module("diffusers_modules.local.transformer_minimax_h3")
    model = tiny_original(module).to(torch.bfloat16)
    timestep = torch.tensor([0.25, 0.75])
    with torch.no_grad():
        expected = model(**packed_inputs(timestep))
        cache = apply_block_cache(model, model.transformer_blocks,
                                  BlockCachePolicy(spans=((1, 1),), reuse_forwards=(1,)))
        computed = model(**packed_inputs(timestep))
        reused = model(**packed_inputs(timestep))  # same inputs: the reused update equals the computed one
    assert all(torch.equal(a, b) for a, b in zip(expected, computed))
    assert cache.report()["reuse_forwards_applied"] == [1]
    for a, b in zip(expected, reused):
        torch.testing.assert_close(a.float(), b.float(), rtol=0.02, atol=0.02)
    cache.remove()
