"""Optional, explicitly loaded CUTLASS group-128 backend; never builds at runtime."""

from pathlib import Path

import torch

_LIBRARY: Path | None = None


def load_library(path: str | Path) -> None:
    """Load an offline-built extension once, refusing a different subsequent binary."""
    global _LIBRARY
    path = Path(path).resolve(strict=True)
    if _LIBRARY is not None:
        if path != _LIBRARY:
            raise RuntimeError("A different CUTLASS g128 library is already loaded")
        return
    torch.ops.load_library(str(path))
    _LIBRARY = path


def validate_operands(a, scale_a, b, scale_b) -> None:
    """Reject invalid inputs before extension dispatch; no implicit copies or transfers."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("INT8 operands must be matrices")
    m, k = a.shape
    n, kb = b.shape
    if min(m, n, k) <= 0 or k != kb or k % 128:
        raise ValueError("Nonempty INT8 operands must share a width divisible by 128")
    if scale_a.shape != (m, k // 128) or scale_b.shape != (n, k // 128):
        raise ValueError("Expected one float32 scale per row and group of 128")
    for tensor, dtype in ((a, torch.int8), (b, torch.int8),
                          (scale_a, torch.float32), (scale_b, torch.float32)):
        if tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError("Expected contiguous INT8 operands and float32 scales")
        if tensor.device != a.device:
            raise ValueError("All operands must be on the same device")


def int8_gemm_g128(a, scale_a, b, scale_b):
    """Sum independently scaled INT32 group products and return BF16 [M, N]."""
    validate_operands(a, scale_a, b, scale_b)
    if _LIBRARY is None:
        raise RuntimeError("Load an offline-built CUTLASS g128 library explicitly first")
    if a.device.type != "cuda":
        raise ValueError("CUTLASS g128 requires CUDA operands")
    return torch.ops.ddo_int8_cutlass.gemm(a, scale_a, b, scale_b)


def int8_linear_g128(x, weight, weight_scale, bias=None):
    """Reuse the existing ConvRot quantizer, changing only the GEMM implementation."""
    from .triton_g128 import quantize_activation_g128

    q, scale = quantize_activation_g128(x.reshape(-1, x.shape[-1]).to(torch.bfloat16))
    out = int8_gemm_g128(q, scale, weight, weight_scale)
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out.reshape(*x.shape[:-1], weight.shape[0]).to(x.dtype)
