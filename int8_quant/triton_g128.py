"""Triton INT8 W8A8 kernels with one scale per 128 input columns on both sides, after group-256 ConvRot.

* `quantize_activation_g128`: rotates each 256-column group of a bfloat16 activation by the orthonormal regular
  Hadamard matrix, factored as H4 (x) H64 (four 64-wide tensor-core products and signed sums per group, each input
  slice read once), then quantizes every 128-column group of each row to INT8 with its own float32 scale.
* `int8_gemm_g128`: `C = sum_g (A_g @ B_g^T) * s_a[:, g] * s_b[:, g]`: each 128-column group is an exact INT8 x INT8
  tensor-core product accumulated in INT32, rescaled by the two group scales and accumulated in float32; the result is
  written in bfloat16. Per-group scales cannot be applied after the whole product, so they live inside the K loop.
* `quantize_weight_g128`: the offline weight side (PyTorch only, also on the CPU): the same rotation and per-group
  symmetric INT8 quantization.

Written for this project from the scheme's definition; no third-party kernel code.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

GROUP = 128
ROTATION = 256


def regular_hadamard(size: int = ROTATION, device=None, dtype=torch.float32) -> torch.Tensor:
    """Orthonormal regular Hadamard matrix (Kronecker powers of a 4x4 core), as used by ConvRot kernels."""
    core = torch.tensor([[1.0, 1.0, 1.0, -1.0], [1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0]])
    matrix = core
    while matrix.shape[0] < size:
        matrix = torch.kron(matrix, core)
    if matrix.shape[0] != size:
        raise ValueError("Regular Hadamard size must be a power of 4")
    return (matrix / size**0.5).to(device=device, dtype=dtype)


@torch.no_grad()
def quantize_weight_g128(weight: torch.Tensor, chunk_rows: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate `weight` [N, K] along K by the regular Hadamard matrix and quantize each 128-column group per row.

    Returns INT8 values [N, K] and float32 scales [N, K / 128]."""
    rows, columns = weight.shape
    if columns % ROTATION:
        raise ValueError(f"Input size {columns} is not a multiple of {ROTATION}")
    h = regular_hadamard(device=weight.device)
    values = torch.empty((rows, columns), dtype=torch.int8, device=weight.device)
    scales = torch.empty((rows, columns // GROUP), dtype=torch.float32, device=weight.device)
    for start in range(0, rows, chunk_rows):
        part = weight[start:start + chunk_rows].float()
        rotated = (part.reshape(part.shape[0], -1, ROTATION) @ h).reshape(part.shape[0], -1, GROUP)
        scale = rotated.abs().amax(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny) / 127
        values[start:start + chunk_rows] = (rotated / scale).round().clamp(-127, 127).to(torch.int8).reshape(
            part.shape)
        scales[start:start + chunk_rows] = scale.squeeze(-1)
    return values, scales


@triton.jit
def _round_half_even(v):
    # Round to nearest, ties to even (torch.round and the weight quantizer), with plain arithmetic so the kernel
    # also runs in the Triton interpreter, which lacks libdevice.rint.
    r = tl.floor(v + 0.5)
    tie_to_odd = ((r - v) == 0.5) & ((r - 2.0 * tl.floor(r * 0.5)) != 0.0)
    return tl.where(tie_to_odd, r - 1.0, r)


@triton.jit
def _quantize_activation_kernel(x_ptr, h_ptr, q_ptr, s_ptr, M, stride_xm, stride_qm, stride_sm,
                                ROWS_PER_PROGRAM: tl.constexpr, BLOCK_M: tl.constexpr):
    # One program per 256-column rotation group and ROWS_PER_PROGRAM rows. The regular Hadamard matrix is a Kronecker
    # power, so H256 = H4 (x) H64. For a row group viewed as four 64-column slices x_0..x_3, the rotation is
    #     y_a = 1/2 * sum_b H4[a, b] (x_b @ H64)        (H4 = the 4 x 4 core, symmetric; H64 orthonormal)
    # i.e. four small tensor-core products with the 8 KB H64 (exact in bfloat16, float32 accumulation) followed by
    # signed float32 sums. Each slice is loaded directly from memory and every intermediate keeps its natural layout:
    # no tl.reshape/tl.permute of dot results (that form was miscompiled by Triton 3.7.1 on SM86, plan 62b). The two
    # 128-column INT8 groups are (y_0, y_1) and (y_2, y_3).
    pid_m = tl.program_id(0)
    rotation = tl.program_id(1)
    c = tl.arange(0, 64)
    h = tl.load(h_ptr + c[:, None] * 64 + c[None, :])
    base = rotation * 256
    for start in range(0, ROWS_PER_PROGRAM, BLOCK_M):
        rows = pid_m * ROWS_PER_PROGRAM + start + tl.arange(0, BLOCK_M)
        row_mask = rows[:, None] < M
        source = x_ptr + rows[:, None] * stride_xm + base + c[None, :]
        z0 = tl.dot(tl.load(source, mask=row_mask, other=0.0).to(h.dtype), h, out_dtype=tl.float32)
        z1 = tl.dot(tl.load(source + 64, mask=row_mask, other=0.0).to(h.dtype), h, out_dtype=tl.float32)
        z2 = tl.dot(tl.load(source + 128, mask=row_mask, other=0.0).to(h.dtype), h, out_dtype=tl.float32)
        z3 = tl.dot(tl.load(source + 192, mask=row_mask, other=0.0).to(h.dtype), h, out_dtype=tl.float32)
        y0 = 0.5 * (z0 + z1 + z2 - z3)
        y1 = 0.5 * (z0 + z1 - z2 + z3)
        y2 = 0.5 * (z0 - z1 + z2 + z3)
        y3 = 0.5 * (z1 + z2 + z3 - z0)
        scale_0 = tl.maximum(tl.maximum(tl.max(tl.abs(y0), axis=1), tl.max(tl.abs(y1), axis=1)),
                             1.1754943508222875e-38) / 127.0
        scale_1 = tl.maximum(tl.maximum(tl.max(tl.abs(y2), axis=1), tl.max(tl.abs(y3), axis=1)),
                             1.1754943508222875e-38) / 127.0
        target = q_ptr + rows[:, None] * stride_qm + base + c[None, :]
        tl.store(target, _quantize_tile(y0, scale_0), mask=row_mask)
        tl.store(target + 64, _quantize_tile(y1, scale_0), mask=row_mask)
        tl.store(target + 128, _quantize_tile(y2, scale_1), mask=row_mask)
        tl.store(target + 192, _quantize_tile(y3, scale_1), mask=row_mask)
        tl.store(s_ptr + rows * stride_sm + rotation * 2, scale_0, mask=rows < M)
        tl.store(s_ptr + rows * stride_sm + rotation * 2 + 1, scale_1, mask=rows < M)


@triton.jit
def _quantize_tile(y, scale):
    q = _round_half_even(y / scale[:, None])
    return tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)


_HADAMARD_64: dict[tuple, torch.Tensor] = {}
ACTIVATION_ROWS_PER_PROGRAM = 512
ACTIVATION_BLOCK_M = 32


def quantize_activation_g128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate and quantize a 2-D bfloat16 activation; returns INT8 [M, K] and float32 scales [M, K / 128]."""
    if x.dim() != 2 or x.shape[1] % ROTATION or x.dtype != torch.bfloat16:
        raise ValueError("Expected a 2-D bfloat16 activation whose width is a multiple of 256")
    x = x.contiguous()
    key = (x.device,)
    if key not in _HADAMARD_64:
        _HADAMARD_64[key] = regular_hadamard(64, device=x.device, dtype=torch.bfloat16).contiguous()
    m, k = x.shape
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    s = torch.empty((m, k // GROUP), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(m, ACTIVATION_ROWS_PER_PROGRAM), k // ROTATION)
    _quantize_activation_kernel[grid](x, _HADAMARD_64[key], q, s, m, x.stride(0), q.stride(0), s.stride(0),
                                      ROWS_PER_PROGRAM=ACTIVATION_ROWS_PER_PROGRAM, BLOCK_M=ACTIVATION_BLOCK_M,
                                      num_warps=4, num_stages=1)
    return q, s


def _gemm_configs():
    # (BLOCK_M, BLOCK_N, warps, stages, GROUP_M); shared memory per stage is (BLOCK_M + BLOCK_N) * 128 bytes, at most
    # 96 KB in total for the 99 KB of an SM86 multiprocessor. Every configuration computes the same per-group products
    # and rescales; only the tiling and scheduling differ. The list keeps the tilings that won on at least one
    # MiniMax-H3 linear shape in an 18-tiling sweep on an RTX 3060 Ti (plan 63); it is a short candidate list, not a
    # per-model choice: the autotuner still picks per weight shape and machine.
    shapes = [(128, 128, 8, 2, 8), (64, 256, 8, 2, 8), (128, 128, 8, 3, 8), (128, 128, 8, 3, 16)]
    return [triton.Config({"BLOCK_M": m, "BLOCK_N": n, "GROUP_M": g}, num_warps=w, num_stages=s)
            for m, n, w, s, g in shapes]


# Keyed on the weight shape (N, K) only: the choice is made once per weight shape and machine and cached on disk,
# so a new resolution or frame count (a new row count M) reuses it instead of tuning and compiling again.
@triton.autotune(configs=_gemm_configs(), key=["N", "K"], cache_results=True)
@triton.jit
def _gemm_g128_kernel(a_ptr, b_ptr, sa_ptr, sb_ptr, c_ptr, M, N, K, stride_am, stride_bn, stride_sam, stride_sag,
                      stride_sbn, stride_sbg,
                      stride_cm, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group_size = GROUP_M * num_n
    first_m = (pid // group_size) * GROUP_M
    size_m = tl.minimum(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group_size) % size_m
    pid_n = (pid % group_size) // size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, 128)
    m_mask = offs_m < M
    n_mask = offs_n < N
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :]
    b_ptrs = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for group in range(0, K // 128):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0)
        b = tl.load(b_ptrs, mask=n_mask[None, :], other=0)
        part = tl.dot(a, b, out_dtype=tl.int32)
        # Scales are read through both strides: [rows, groups] or a group-major layout (contiguous per group).
        scale_a = tl.load(sa_ptr + offs_m * stride_sam + group * stride_sag, mask=m_mask, other=0.0)
        scale_b = tl.load(sb_ptr + offs_n * stride_sbn + group * stride_sbg, mask=n_mask, other=0.0)
        acc += part.to(tl.float32) * scale_a[:, None] * scale_b[None, :]
        a_ptrs += 128
        b_ptrs += 128
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :], acc.to(tl.bfloat16),
             mask=m_mask[:, None] & n_mask[None, :])


def int8_gemm_g128(a: torch.Tensor, scale_a: torch.Tensor, b: torch.Tensor, scale_b: torch.Tensor) -> torch.Tensor:
    """`A [M, K] int8` x `B [N, K] int8` with per-128-column scales; returns bfloat16 [M, N]."""
    m, k = a.shape
    n = b.shape[0]
    if b.shape[1] != k or k % GROUP or scale_a.shape != (m, k // GROUP) or scale_b.shape != (n, k // GROUP):
        raise ValueError("Incompatible INT8 group-128 operands")
    a, b = a.contiguous(), b.contiguous()
    c = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)
    _gemm_g128_kernel[grid](a, b, scale_a, scale_b, c, m, n, k, a.stride(0), b.stride(0), scale_a.stride(0),
                            scale_a.stride(1), scale_b.stride(0), scale_b.stride(1), c.stride(0))
    return c


def int8_linear_g128(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
                     bias: torch.Tensor | None = None) -> torch.Tensor:
    """Linear with a rotated INT8 weight [N, K] and its per-128 scales [N, K / 128]; output in x's dtype."""
    x_2d = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
    q, s = quantize_activation_g128(x_2d)
    out = int8_gemm_g128(q, s, weight, weight_scale)
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out.reshape(*x.shape[:-1], weight.shape[0]).to(x.dtype)
