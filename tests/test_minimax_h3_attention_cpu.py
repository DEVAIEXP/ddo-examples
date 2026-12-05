"""MiniMax-H3 attention dispatch override and the generic transformer attention selection (CPU only)."""

import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "modular_diffusers" / "custom_blocks" / "minimax_h3"
sys.path.insert(0, str(ROOT))

needs_blocks = pytest.mark.skipif(not (BLOCKS / "modular_config.json").is_file(),
                                  reason="the ignored minimax_h3 custom-block clone is not present")


@pytest.fixture
def transformer_module(monkeypatch):
    import torch
    from diffusers import ModularPipelineBlocks

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("CPU tests must not initialize CUDA"))
    ModularPipelineBlocks.from_pretrained(str(BLOCKS), trust_remote_code=True)
    return importlib.import_module("diffusers_modules.local.transformer_minimax_h3")


def reference_attention(query, key, value):
    import torch

    query, key, value = (tensor.transpose(1, 2) for tensor in (query, key, value))
    return torch.nn.functional.scaled_dot_product_attention(query, key, value).transpose(1, 2)


@needs_blocks
def test_override_routes_all_blocks_but_the_dense_first_and_resets(transformer_module):
    import torch

    from tests.test_minimax_h3_adaln_free_load_cpu import packed_inputs, tiny_original

    model = tiny_original(transformer_module)
    timestep = torch.tensor([0.25, 0.75])
    with torch.no_grad():
        expected = model(**packed_inputs(timestep))
    calls = []

    def kernel(query, key, value):
        calls.append(query.shape)
        return reference_attention(query, key, value)

    assert model.set_attention_dispatch_override(kernel) == [1, 2]  # block 0 stays dense by default
    with torch.no_grad():
        observed = model(**packed_inputs(timestep))
    assert len(calls) == 2 and all(len(shape) == 4 for shape in calls)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(expected, observed))
    model.reset_attention_dispatch_override()
    calls.clear()
    with torch.no_grad():
        restored = model(**packed_inputs(timestep))
    assert not calls and all(torch.equal(a, b) for a, b in zip(expected, restored))
    assert all(block.attn.processor.attention_dispatch_override is None for block in model.transformer_blocks)
    assert model.token_refiner is not None  # the refiner is never routed


@needs_blocks
def test_override_validates_blocks_and_output(transformer_module):
    import torch

    from tests.test_minimax_h3_adaln_free_load_cpu import packed_inputs, tiny_original

    model = tiny_original(transformer_module)
    with pytest.raises(ValueError, match="dense block"):
        model.set_attention_dispatch_override(reference_attention, dense_blocks=(3,))
    assert model.set_attention_dispatch_override(reference_attention, dense_blocks=()) == [0, 1, 2]
    model.set_attention_dispatch_override(lambda q, k, v: q[:, :1])
    with pytest.raises(ValueError, match="shaped and typed like the query"), torch.no_grad():
        model(**packed_inputs(torch.tensor([0.25, 0.75])))


class FakeDiffusersModel:
    def __init__(self):
        self.events = []

    def set_attention_backend(self, name):
        self.events.append(("backend", name))

    def reset_attention_backend(self):
        self.events.append(("reset_backend",))


class FakeTransformer(FakeDiffusersModel):
    def set_attention_dispatch_override(self, kernel):
        self.kernel = kernel
        self.events.append(("override",))
        return [1, 2]

    def reset_attention_dispatch_override(self):
        self.events.append(("reset_override",))


def test_default_changes_nothing_and_diffusers_backends_reset_after_errors():
    from scripts.helpers.transformer_attention import transformer_attention

    model, metrics = FakeTransformer(), {}
    with transformer_attention(model, "default", metrics):
        pass
    assert model.events == [] and metrics["transformer_attention"] == {"requested": "default"}
    with pytest.raises(RuntimeError, match="denoise failed"):
        with transformer_attention(model, "cudnn", metrics):
            raise RuntimeError("denoise failed")
    assert model.events == [("backend", "_native_cudnn"), ("reset_backend",)]
    with transformer_attention(model, "flash-attn2", metrics) as record:
        assert record["diffusers_backend"] == "flash" and record["applied"]
    with transformer_attention(model, "sage", metrics) as record:
        assert record["diffusers_backend"] == "_sage_qk_int8_pv_fp16_cuda" and record["applied"]
    with pytest.raises(ValueError):
        with transformer_attention(model, "unknown-kernel", metrics):
            pass


def test_sol_uses_the_model_override_with_dense_flash_blocks_and_counts_calls(monkeypatch):
    import types

    from scripts.helpers import transformer_attention as attention

    monkeypatch.setattr(attention, "load_sol_attention",
                        lambda: (lambda q, k, v: q, types.SimpleNamespace(__file__="sol_interface.py")))
    model, metrics = FakeTransformer(), {}
    with attention.transformer_attention(model, "sol-attn", metrics) as record:
        model.kernel("q", "k", "v")
        model.kernel("q", "k", "v")
    assert model.events == [("backend", "flash"), ("override",), ("reset_override",), ("reset_backend",)]
    assert record["sol_blocks"] == [1, 2] and record["sol_calls"] == 2
    assert record["sol_policy"]["tau"] == 1.0 and record["sol_policy"]["thresh_type"] == "diag"
    with pytest.raises(TypeError, match="set_attention_dispatch_override"):
        with attention.transformer_attention(FakeDiffusersModel(), "sol-attn", {}):
            pass


def test_operator_trace_counts_only_attention_operators_of_the_region():
    import torch

    from scripts.helpers.transformer_attention import transformer_attention

    query = torch.randn(1, 2, 4, 8)
    with transformer_attention(FakeTransformer(), "default", {}, trace_operators=True) as record:
        for _ in range(3):
            torch.nn.functional.scaled_dot_product_attention(query, query, query)
        torch.matmul(query, query.transpose(-1, -2))
    operators = record["pytorch_attention_operators"]
    assert operators.get("aten::scaled_dot_product_attention") == 3
    assert all("attention" in name for name in operators) and record["profiler_finalize_sec"] >= 0
    with transformer_attention(FakeTransformer(), "default", {}) as untraced:
        pass
    assert "pytorch_attention_operators" not in untraced


def test_default_attention_keeps_the_saved_profile_names(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_dynamic_modular_vmm.py", "--help"])
    from scripts.minimax_h3.run_dynamic_modular_vmm import parse_args

    optimized = ["--ddo-profile", "auto", "--text-encoder-read-layers-only", "--adaln-free-transformer"]
    assert parse_args(optimized).ddo_profile == "minimax-h3-864x480x124-a1f00b14"
    assert parse_args(["--ddo-profile", "auto"]).ddo_profile == "minimax-h3-864x480x124-7ea270f1"
    cudnn = parse_args(optimized + ["--transformer-attention", "cudnn"]).ddo_profile
    assert cudnn != "minimax-h3-864x480x124-a1f00b14"
