"""Operand contracts and optional backend isolation, without CUDA initialization."""

import sys
from types import SimpleNamespace

import pytest
import torch

from int8_quant import cutlass_g128 as backend


@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CPU-only test initialized CUDA"))
    monkeypatch.setattr(backend, "_LIBRARY", None)


def operands():
    return (torch.zeros(3, 256, dtype=torch.int8), torch.ones(3, 2),
            torch.zeros(5, 256, dtype=torch.int8), torch.ones(5, 2))


def test_valid_operands_and_no_implicit_build():
    backend.validate_operands(*operands())
    with pytest.raises(RuntimeError, match="offline-built"):
        backend.int8_gemm_g128(*operands())
    assert "torch.utils.cpp_extension" not in backend.__dict__


@pytest.mark.parametrize("index,value", [
    (0, torch.zeros(3, 256)), (0, torch.zeros(3, 129, dtype=torch.int8)),
    (0, torch.zeros(0, 256, dtype=torch.int8)), (0, torch.zeros(256, dtype=torch.int8)),
    (2, torch.zeros(5, 128, dtype=torch.int8)), (1, torch.ones(3, 1)),
    (3, torch.ones(5, 2, dtype=torch.bfloat16)),
    (0, torch.zeros(256, 3, dtype=torch.int8).T),
])
def test_invalid_operands(index, value):
    args = list(operands())
    args[index] = value
    with pytest.raises(ValueError):
        backend.validate_operands(*args)


def test_load_is_explicit_and_single_binary(tmp_path, monkeypatch):
    first, other = tmp_path / "one.pyd", tmp_path / "two.pyd"
    first.touch()
    other.touch()
    calls = []
    monkeypatch.setattr(torch.ops, "load_library", calls.append)
    backend.load_library(first)
    backend.load_library(first)
    assert calls == [str(first)]
    with pytest.raises(RuntimeError, match="different"):
        backend.load_library(other)


def test_cpu_operands_are_not_dispatched(monkeypatch, tmp_path):
    monkeypatch.setattr(backend, "_LIBRARY", tmp_path / "loaded.pyd")
    with pytest.raises(ValueError, match="CUDA operands"):
        backend.int8_gemm_g128(*operands())


def test_existing_layer_still_defaults_to_triton(monkeypatch):
    from int8_quant import Int8Linear
    sentinel = object()
    calls = []
    def forward(*args):
        calls.append(args)
        return sentinel
    monkeypatch.setitem(sys.modules, "int8_quant.triton_g128", SimpleNamespace(int8_linear_g128=forward))
    layer = Int8Linear(256, 5, group_size=128)
    x = torch.zeros(3, 256, dtype=torch.bfloat16)
    assert layer(x) is sentinel
    assert calls == [(x, layer.weight, layer.weight_scale, None)]
