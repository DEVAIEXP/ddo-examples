"""Opt-in transformer attention kernels for runners (model-agnostic).

`default` keeps the model's Diffusers attention dispatch. `cudnn` and `flash-attn2` select the Diffusers attention
backends `_native_cudnn` (PyTorch SDPA restricted to cuDNN) and `flash` (the FlashAttention 2 package) with the
public `set_attention_backend` API: same math, a different summation order, so the output is no longer bitwise
identical to the default kernel. `sage` selects the Diffusers backend `_sage_qk_int8_pv_fp16_cuda` (SageAttention 2
with INT8 query/key and FP16 probability/value, optional `sageattention` package): a quantized approximation whose
output must be validated like Sol's. `sol-attn` loads the bundled Sol-Attn sparse kernel (Triton backend, `tau=1.0`,
`thresh_type='diag'`, the LTX video policy) and hands it to the model's `set_attention_dispatch_override`, which
belongs to the model's custom blocks and decides which blocks stay dense; those dense blocks run `flash-attn2`. Sol is
an approximation whose output must be validated visually. Selections are reset after the region, and
`metrics["transformer_attention"]` records the backend and the Sol dispatch count.

`--trace-attention-operators` (diagnostic, as in the LTX video runner) profiles the region with the PyTorch CPU
profiler and records how many times each attention operator ran, so an operator-check run proves which kernel
executed (for example `aten::_scaled_dot_product_cudnn_attention`, `flash_attn::_flash_attn_forward` or the Sol
marker `ddo::sol_attn_triton`); a requested backend is not evidence by itself. Profiling adds host overhead, so time
a separate run without it. Its finalization time is recorded apart.
"""

from contextlib import contextmanager, nullcontext
from time import perf_counter

SOL_OPERATOR = "ddo::sol_attn_triton"

TRANSFORMER_ATTENTION_BACKENDS = ("default", "cudnn", "flash-attn2", "sage", "sol-attn")
# `sage` is SageAttention 2's INT8 query/key, FP16 probability/value kernel (`sageattn_qk_int8_pv_fp16_cuda`): the
# variant its Windows builds recommend as the least prone to quantization overflow, and the one Ampere GPUs run.
DIFFUSERS_BACKENDS = {"cudnn": "_native_cudnn", "flash-attn2": "flash", "sage": "_sage_qk_int8_pv_fp16_cuda",
                      "sol-attn": "flash"}
SOL_POLICY = {"backend": "triton", "tau": 1.0, "thresh_type": "diag"}


def add_transformer_attention_argument(parser):
    parser.add_argument(
        "--transformer-attention", choices=TRANSFORMER_ATTENTION_BACKENDS, default="default",
        help="Transformer attention kernel: default (Diffusers native SDPA), cudnn or flash-attn2 (same math, other "
             "summation order), sage (SageAttention 2, INT8 query/key: a quantized approximation; needs the "
             "sageattention package), sol-attn (sparse approximation; the model's dense blocks run flash-attn2).")
    parser.add_argument("--trace-attention-operators", action="store_true",
                        help="Count the PyTorch attention operators executed during denoising (diagnostic "
                             "operator check; adds host overhead, time a separate run without it).")
    return parser


def _attention_operator(name):
    return ((name.startswith("aten::") and "attention" in name) or name == "flash_attn::_flash_attn_forward"
            or name == SOL_OPERATOR or name.startswith("sageattention::"))


class _CountedKernel:
    def __init__(self, kernel):
        self.kernel = kernel
        self.calls = 0

    def __call__(self, query, key, value):
        self.calls += 1
        return self.kernel(query, key, value)


def load_sol_attention():
    """The bundled Sol-Attn kernel on `(batch, tokens, heads, 128)` CUDA bfloat16 tensors, and its interface."""
    import torch

    from kernels.sol_loader import load_interface

    interface = load_interface()
    if interface.get_sol_attn_backend(0) != "triton":
        raise RuntimeError("The Sol-Attn option requires the Triton backend")
    sol_attn = interface.sol_attn

    def sparse(query, key, value):
        if query.shape[-1] != 128 or query.dtype != torch.bfloat16 or query.device.type != "cuda":
            raise ValueError("Sol-Attn needs CUDA bfloat16 (batch, tokens, heads, 128) tensors.")
        # A named range for the operator check; a no-op unless a profiler is recording.
        with torch.profiler.record_function(SOL_OPERATOR):
            return sol_attn(*(tensor.contiguous() for tensor in (query, key, value)),
                            tau=SOL_POLICY["tau"], thresh_type=SOL_POLICY["thresh_type"])

    return sparse, interface


@contextmanager
def transformer_attention(transformer, backend, metrics, *, trace_operators=False):
    """Select `backend` for `transformer` inside the region (optionally counting attention operators); reset after."""
    record = None
    with _selected_backend(transformer, backend, metrics) as record:
        if not trace_operators:
            yield record
            return
        from torch.profiler import ProfilerActivity, profile

        trace = profile(activities=[ProfilerActivity.CPU])
        with trace:
            yield record
        started = perf_counter()
        record["pytorch_attention_operators"] = {
            event.key: event.count for event in trace.key_averages() if _attention_operator(event.key)}
        record["profiler_finalize_sec"] = round(perf_counter() - started, 4)


@contextmanager
def _selected_backend(transformer, backend, metrics):
    if backend not in TRANSFORMER_ATTENTION_BACKENDS:
        raise ValueError(f"Unsupported transformer attention backend: {backend!r}")
    record = {"requested": backend}
    metrics["transformer_attention"] = record
    if backend == "default":
        yield record
        return
    if backend == "sol-attn" and not hasattr(transformer, "set_attention_dispatch_override"):
        raise TypeError(f"{type(transformer).__name__} has no set_attention_dispatch_override for Sol-Attn.")
    counted = None
    try:
        transformer.set_attention_backend(DIFFUSERS_BACKENDS[backend])
        record["diffusers_backend"] = DIFFUSERS_BACKENDS[backend]
        if backend == "sol-attn":
            sparse, interface = load_sol_attention()
            counted = _CountedKernel(sparse)
            record["sol_blocks"] = transformer.set_attention_dispatch_override(counted)
            record["sol_policy"] = dict(SOL_POLICY, interface=str(interface.__file__))
        record["applied"] = True
        yield record
    finally:
        if backend == "sol-attn" and hasattr(transformer, "reset_attention_dispatch_override"):
            transformer.reset_attention_dispatch_override()
        transformer.reset_attention_backend()
        if counted is not None:
            record["sol_calls"] = counted.calls
