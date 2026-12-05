"""Simulated INT8 W8A8 linears (provisional local module, model-agnostic).

Purpose: judge the output quality of INT8 W8A8 inference before writing INT8 kernels, checkpoints or loaders. With
per-row activation scales and per-output-channel weight scales the scales factor out of the matrix product:

    y = (s_x * s_w^T) * (q_x @ q_w^T),    q_x, q_w integers in [-127, 127]

Integers up to 127 are exact in bfloat16 and the bfloat16 GEMM accumulates in float32, so
`linear(q_x, q_w) * s_x * s_w` reproduces the integer product (sums stay far below the float32 integer limit
relative to their size) and differs from a fused INT8 kernel only by one extra bfloat16 rounding of the product
before the rescale. The output therefore has the quality of real W8A8 inference. The time does not: the product
still runs as a bfloat16 GEMM, plus the quantization passes.

`Int8SimulationMode` intercepts `torch.nn.functional.linear` only for the listed weight parameters (by object
identity) and leaves every other call, every module `forward`, the parameters and their storage untouched, so offload
hooks and weight mapping keep working. Without the mode nothing changes. The output changes with the mode, so every
use must be validated on the generated media.

Optional ConvRot (`rotation_group=256`): before quantization, activations and weights are rotated along the input
dimension by the same orthonormal block-diagonal Hadamard matrix, `x W^T = (x H)(W H)^T`, which spreads an outlier
channel over its group so one large channel no longer inflates a whole row's scale. Real kernels rotate the weights
once offline; the simulation rotates them on every call.

Optional statistics (`stats_every=N`): every N-th row chunk the exact bfloat16 product is also computed, and the
relative L2 error of the simulated output is accumulated per target and forward, to locate the layers and steps
that lose accuracy.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

REPORT_SCHEMA = "int8_simulation_report_v2"
SCHEMES = {0: "rowwise_activation_per_channel_weight", 256: "convrot256_rowwise_activation_per_channel_weight"}
QMAX = 127


def quantize_rows(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT8 quantization with one scale per row of a 2-D tensor.

    Returns the integer values (as float32, in [-127, 127]) and the float32 scales `[rows, 1]`. An all-zero row gets a
    tiny scale and zero values.
    """
    values = tensor.float()
    scale = values.abs().amax(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny) / QMAX
    return (values / scale).round_().clamp_(-QMAX, QMAX), scale


_HADAMARD: dict[tuple[int, torch.device], torch.Tensor] = {}


def hadamard(size: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Orthonormal Sylvester Hadamard matrix (float32); `size` must be a power of two."""
    if size < 1 or size & (size - 1):
        raise ValueError("Hadamard size must be a power of two")
    key = (size, torch.device(device))
    if key not in _HADAMARD:
        matrix = torch.ones(1, 1)
        while matrix.shape[0] < size:
            matrix = torch.cat([torch.cat([matrix, matrix], 1), torch.cat([matrix, -matrix], 1)], 0)
        _HADAMARD[key] = (matrix / size**0.5).to(device)
    return _HADAMARD[key]


def rotate(tensor: torch.Tensor, group: int) -> torch.Tensor:
    """Float32 `tensor @ blockdiag(H, ..., H)` along the last dimension (groups of `group` columns); 0 = no rotation."""
    values = tensor.float()
    if not group:
        return values
    columns = values.shape[-1]
    if columns % group:
        raise ValueError(f"Rotation group {group} does not divide the input dimension {columns}")
    grouped = values.reshape(*values.shape[:-1], columns // group, group)
    return (grouped @ hadamard(group, values.device)).reshape(values.shape)


def _quantized_weight(weight: torch.Tensor, chunk_rows: int, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    rows = weight.shape[0]
    values = torch.empty(weight.shape, dtype=torch.bfloat16, device=weight.device)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=weight.device)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        q, s = quantize_rows(rotate(weight[start:end], group))
        values[start:end] = q
        scales[start:end] = s
    return values, scales


class ErrorAccumulator:
    """Sums of squared error and squared reference over sampled output chunks."""

    def __init__(self):
        self.error = 0.0
        self.reference = 0.0

    @torch.no_grad()
    def add(self, simulated: torch.Tensor, reference: torch.Tensor) -> None:
        reference = reference.detach().float()
        self.error += float((simulated.detach().float() - reference).square().sum())
        self.reference += float(reference.square().sum())

    def relative(self) -> float | None:
        return (self.error / self.reference) ** 0.5 if self.reference > 0 else None


def simulated_int8_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None,
                          chunk_rows: int = 2048, rotation_group: int = 0, stats: ErrorAccumulator | None = None,
                          stats_every: int = 4) -> torch.Tensor:
    """`F.linear(x, weight, bias)` with simulated per-row INT8 activations and per-channel INT8 weights.

    Rows of `x` are processed `chunk_rows` at a time to bound the float32 temporaries. `rotation_group` (0 or a power
    of two dividing the input dimension) applies ConvRot. With `stats`, every `stats_every`-th chunk is also computed
    as the exact bfloat16 product and compared. The result has `x`'s dtype.
    """
    if chunk_rows < 1 or stats_every < 1:
        raise ValueError("chunk_rows and stats_every must be positive")
    if weight.dim() != 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError(f"Incompatible shapes {tuple(x.shape)} and {tuple(weight.shape)}")
    weight_values, weight_scales = _quantized_weight(weight, chunk_rows, rotation_group)
    weight_scales = weight_scales.reshape(1, -1)
    x_2d = x.reshape(-1, x.shape[-1])
    out = torch.empty((x_2d.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    for index, start in enumerate(range(0, x_2d.shape[0], chunk_rows)):
        end = min(start + chunk_rows, x_2d.shape[0])
        q, s = quantize_rows(rotate(x_2d[start:end], rotation_group))
        product = F.linear(q.to(torch.bfloat16), weight_values).float()
        product.mul_(s).mul_(weight_scales)
        if bias is not None:
            product.add_(bias.float())
        out[start:end] = product
        if stats is not None and index % stats_every == 0:
            stats.add(out[start:end], F.linear(x_2d[start:end], weight, bias))
    return out.reshape(*x.shape[:-1], weight.shape[0])


class Int8SimulationMode(TorchFunctionMode):
    """Route `F.linear` calls whose weight is one of `parameters` through `simulated_int8_linear`.

    `parameters` is an iterable of parameters or a mapping `name -> parameter` (names label the statistics). Call
    `begin_forward()` at the start of every model forward (for example from a forward pre-hook). With
    `require_every_target` each forward must intercept every listed parameter at least once (a model may call a
    linear several times, for example over row chunks); a forward that misses one raises at the next boundary and in
    `finish()`, so a lost parameter identity cannot pass silently.
    """

    def __init__(self, parameters: Iterable[torch.nn.Parameter] | Mapping[str, torch.nn.Parameter], *,
                 chunk_rows: int = 2048, rotation_group: int = 0, stats_every: int | None = None,
                 require_every_target: bool = True, group_size: int = 0):
        super().__init__()
        if group_size and rotation_group != 256:
            raise ValueError("Grouped INT8 simulation uses the group-256 regular Hadamard rotation")
        self.group_size = group_size
        named = parameters.items() if isinstance(parameters, Mapping) else enumerate(parameters)
        self._names = {id(parameter): str(name) for name, parameter in named}
        if not self._names:
            raise ValueError("No parameters to simulate")
        if rotation_group not in SCHEMES:
            raise ValueError(f"rotation_group must be one of {sorted(SCHEMES)}")
        self._order = list(self._names)
        self.chunk_rows = chunk_rows
        self.rotation_group = rotation_group
        self.stats_every = stats_every
        self.require_every_target = require_every_target
        self.calls = 0
        self.calls_per_forward: list[int] = []
        self.targets_per_forward: list[int] = []
        self.errors_per_forward: list[list[float | None]] = []
        self._seen: set[int] = set()
        self._stats: dict[int, ErrorAccumulator] = {}
        self._forward_open = False

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.linear:
            weight = args[1] if len(args) > 1 else kwargs.get("weight")
            if id(weight) in self._names:
                x = args[0] if args else kwargs["input"]
                bias = args[2] if len(args) > 2 else kwargs.get("bias")
                self.calls += 1
                stats = None
                if self._forward_open:
                    self.calls_per_forward[-1] += 1
                    self._seen.add(id(weight))
                    if self.stats_every:
                        stats = self._stats.setdefault(id(weight), ErrorAccumulator())
                if self.group_size:
                    return simulated_grouped_linear(x, weight, bias, self.group_size, self.chunk_rows, stats,
                                                    self.stats_every or 1)
                return simulated_int8_linear(x, weight, bias, self.chunk_rows, self.rotation_group, stats,
                                             self.stats_every or 1)
        return func(*args, **kwargs)

    def _check_last_forward(self) -> None:
        if not self._forward_open:
            return
        self.targets_per_forward.append(len(self._seen))
        if self.stats_every:
            self.errors_per_forward.append([
                None if key not in self._stats or self._stats[key].relative() is None
                else round(self._stats[key].relative(), 6)
                for key in self._order])
        if self.require_every_target and len(self._seen) != len(self._names):
            raise RuntimeError(f"INT8 simulation intercepted {len(self._seen)} of {len(self._names)} target "
                               f"linears in forward {len(self.calls_per_forward) - 1}")

    def begin_forward(self) -> None:
        self._check_last_forward()
        self.calls_per_forward.append(0)
        self._seen = set()
        self._stats = {}
        self._forward_open = True

    def finish(self) -> None:
        self._check_last_forward()
        self._forward_open = False

    def report(self) -> dict:
        scheme = (f"convrot{self.rotation_group}_regular_activation_g{self.group_size}_weight_g{self.group_size}"
                  if self.group_size else SCHEMES[self.rotation_group])
        report = {"schema": REPORT_SCHEMA, "scheme": scheme, "qmax": QMAX, "group_size": self.group_size,
                  "rotation_group": self.rotation_group, "chunk_rows": self.chunk_rows,
                  "targets": len(self._names), "calls": self.calls,
                  "require_every_target": self.require_every_target,
                  "calls_per_forward": list(self.calls_per_forward),
                  "targets_per_forward": list(self.targets_per_forward)}
        if self.stats_every:
            report.update(stats_every=self.stats_every, error_metric="relative_l2_vs_bfloat16_sampled_chunks",
                          target_names=[self._names[key] for key in self._order],
                          relative_error_per_forward=self.errors_per_forward)
        return report


# --- Scheme comparison (diagnostic): error of several quantization schemes on the same real inputs -------------------

COMPARISON_SCHEMA = "int8_scheme_comparison_v1"


def regular_hadamard(size: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Orthonormal "regular" Hadamard matrix built from a 4x4 core by Kronecker products (size a power of 4), the
    construction used by the ConvRot kernels (comfy-kitchen, SDNQ)."""
    core = torch.tensor([[1.0, 1.0, 1.0, -1.0], [1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0]])
    matrix = core
    while matrix.shape[0] < size:
        matrix = torch.kron(matrix, core)
    if matrix.shape[0] != size:
        raise ValueError("Regular Hadamard size must be a power of 4")
    return (matrix / size**0.5).to(device)


def effective_group(columns: int, group: int) -> int:
    """`group` if it divides `columns`, otherwise the largest power of two below it that does (as SDNQ falls back
    for weights whose input size is not a multiple of the requested group); 0 means the whole row."""
    if not group:
        return columns
    while group > 1 and columns % group:
        group //= 2
    return group


def _grouped(values: torch.Tensor, group: int) -> torch.Tensor:
    columns = values.shape[-1]
    group = effective_group(columns, group)
    return values.reshape(*values.shape[:-1], columns // group, group)


def fake_quant_symmetric(values: torch.Tensor, group: int = 0, qmax: int = QMAX) -> torch.Tensor:
    """Quantize-dequantize along the last dimension with one symmetric scale per `group` columns (0 = whole row)."""
    grouped = _grouped(values.float(), group)
    scale = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny) / qmax
    return ((grouped / scale).round_().clamp_(-qmax, qmax) * scale).reshape(values.shape)


def fake_quant_asymmetric(values: torch.Tensor, group: int, levels: int = 255) -> torch.Tensor:
    """Quantize-dequantize with an unsigned code, one scale and zero point per `group` columns (as uint8 weights)."""
    grouped = _grouped(values.float(), group)
    low = grouped.amin(dim=-1, keepdim=True)
    high = grouped.amax(dim=-1, keepdim=True)
    scale = ((high - low) / levels).clamp_min(torch.finfo(torch.float32).tiny)
    zero = (-low / scale).round_()
    codes = (grouped / scale).round_().add_(zero).clamp_(0, levels)
    return ((codes - zero) * scale).reshape(values.shape)


# name -> (activation quantizer or None for bfloat16 activations, weight quantizer); all rotate by group-256 regular
# Hadamard first, as the ConvRot kernels do.
COMPARISON_SCHEMES = {
    "w8a8_row_channel": (lambda x: fake_quant_symmetric(x, 0), lambda w: fake_quant_symmetric(w, 0)),
    "w8a16_uint8_g1024": (None, lambda w: fake_quant_asymmetric(w, 1024)),
    "w8a8_row_wg1024": (lambda x: fake_quant_symmetric(x, 0), lambda w: fake_quant_symmetric(w, 1024)),
    "w8a8_ag128_channel": (lambda x: fake_quant_symmetric(x, 128), lambda w: fake_quant_symmetric(w, 0)),
    "w8a8_ag128_wg128": (lambda x: fake_quant_symmetric(x, 128), lambda w: fake_quant_symmetric(w, 128)),
}


@torch.no_grad()
def compare_schemes(x: torch.Tensor, weight: torch.Tensor, accumulators: dict[str, ErrorAccumulator],
                    rotation_group: int = 256, column_chunk: int = 4096) -> None:
    """Add, for every scheme, the squared error of its output against the exact float32 product of `x` (rows) and
    `weight`. Output columns are processed `column_chunk` at a time to bound memory."""
    h = regular_hadamard(rotation_group, x.device)

    def rotated(values):
        return (_grouped(values.float(), rotation_group) @ h).reshape(values.shape)

    x32 = x.reshape(-1, x.shape[-1]).float()
    x_rot = rotated(x32)
    activations = {name: (x_rot if quant is None else quant(x_rot)) for name, (quant, _) in COMPARISON_SCHEMES.items()}
    for start in range(0, weight.shape[0], column_chunk):
        w32 = weight[start:start + column_chunk].float()
        reference = x32 @ w32.T
        w_rot = rotated(w32)
        for name, (_, weight_quant) in COMPARISON_SCHEMES.items():
            accumulators[name].add(activations[name] @ weight_quant(w_rot).T, reference)


class SchemeComparisonMode(TorchFunctionMode):
    """Leave every `F.linear` result unchanged and, for the listed weights on selected forwards, record the error of
    each scheme in `COMPARISON_SCHEMES` on sampled row chunks of the real inputs."""

    def __init__(self, parameters: Mapping[str, torch.nn.Parameter], *, forwards: Iterable[int],
                 chunk_rows: int = 2048, sample_chunks: Iterable[int] = (3, -1)):
        super().__init__()
        self._names = {id(parameter): str(name) for name, parameter in parameters.items()}
        self._order = list(self._names)
        self.forwards = set(forwards)
        self.chunk_rows = chunk_rows
        self.sample_chunks = tuple(sample_chunks)
        self.forward_index = -1
        self.results: dict[int, dict[str, dict[str, float | None]]] = {}
        self._current: dict[int, dict[str, ErrorAccumulator]] = {}

    def begin_forward(self) -> None:
        self._close_forward()
        self.forward_index += 1

    def _close_forward(self) -> None:
        if self._current:
            self.results[self.forward_index] = {
                self._names[key]: {name: acc.relative() for name, acc in accumulators.items()}
                for key, accumulators in self._current.items()}
            self._current = {}

    def finish(self) -> None:
        self._close_forward()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if func is F.linear and self.forward_index in self.forwards:
            weight = args[1] if len(args) > 1 else kwargs.get("weight")
            if id(weight) in self._names:
                x = args[0] if args else kwargs["input"]
                rows = x.reshape(-1, x.shape[-1])
                chunks = list(range(0, rows.shape[0], self.chunk_rows))
                accumulators = self._current.setdefault(
                    id(weight), {name: ErrorAccumulator() for name in COMPARISON_SCHEMES})
                for index in self.sample_chunks:
                    start = chunks[index]
                    compare_schemes(rows[start:start + self.chunk_rows], weight, accumulators)
        return result

    def report(self) -> dict:
        return {"schema": COMPARISON_SCHEMA, "schemes": list(COMPARISON_SCHEMES), "rotation": "regular_hadamard_256",
                "chunk_rows": self.chunk_rows, "sample_chunks": list(self.sample_chunks),
                "forwards": sorted(self.forwards), "metric": "relative_l2_vs_float32_product",
                "group_rule": "largest power of two <= the named group dividing the input size (5376 -> 256)",
                "relative_error": {str(forward): values for forward, values in sorted(self.results.items())}}


@torch.no_grad()
def simulated_grouped_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None,
                             group_size: int = 128, chunk_rows: int = 2048, stats: ErrorAccumulator | None = None,
                             stats_every: int = 4, rotation_group: int = 256, column_chunk: int = 4096) -> torch.Tensor:
    """`F.linear` with INT8 activations and weights that both carry one scale per `group_size` input columns, after
    the group-256 regular Hadamard rotation (the ConvRot kernels' matrix).

    Per-group scales do not factor out of the product, so both sides are dequantized and multiplied in float32 with
    TF32 tensor cores (input rounding ~5e-4 relative, small against the ~7e-3 quantization error measured for this
    scheme); the matmul precision setting is restored afterwards. The weight is quantized once per call, in
    `column_chunk` output rows at a time; the result has `x`'s dtype.
    """
    h = regular_hadamard(rotation_group, x.device)

    def rotated(values):
        return (_grouped(values.float(), rotation_group) @ h).reshape(values.shape)

    weight_dq = torch.empty(weight.shape, dtype=torch.float32, device=weight.device)
    for start in range(0, weight.shape[0], column_chunk):
        weight_dq[start:start + column_chunk] = fake_quant_symmetric(rotated(weight[start:start + column_chunk]),
                                                                     group_size)
    x_2d = x.reshape(-1, x.shape[-1])
    out = torch.empty((x_2d.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for index, start in enumerate(range(0, x_2d.shape[0], chunk_rows)):
            end = min(start + chunk_rows, x_2d.shape[0])
            product = fake_quant_symmetric(rotated(x_2d[start:end]), group_size) @ weight_dq.T
            if bias is not None:
                product.add_(bias.float())
            out[start:end] = product
            if stats is not None and index % stats_every == 0:
                stats.add(out[start:end], F.linear(x_2d[start:end], weight, bias))
    finally:
        torch.set_float32_matmul_precision(precision)
    return out.reshape(*x.shape[:-1], weight.shape[0])
