"""Diagnostic MiniMax-H3 entry: where one transformer block spends its GPU time, and what torch.compile could gain.

Builds a single `MiniMaxH3TransformerBlock` (without its AdaLN projection, as the AdaLN-free recipe runs), loads its
weights for `--block` from the original checkpoint shards and keeps it resident on the GPU, so offload transport is
not part of the measurement. The inputs are random tensors of the real 864x480, 124-frame packed shape (15828 rows by
default) with a random AdaLN modulation table; timing does not depend on their values.

For each attention backend it reports:

* the median eager block time over `--iterations` CUDA-event timed runs;
* the CUDA kernel time of one profiled forward, split into matrix multiplications, attention and everything else
  (normalization, modulation, RoPE, SwiGLU activation, residual adds and copies), with the largest kernels;
* with `--compile`, the median time of `torch.compile(block)` and the largest difference from the eager output.

A resident whole-block compile is an upper bound for what compiling the non-matmul parts can gain under DDO, where the
weights move between forwards. Measuring is exact; it writes nothing but the JSON report.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.helpers.pytorch_allocator import configure_pytorch_allocator

configure_pytorch_allocator()

BLOCKS = ROOT / "modular_diffusers" / "custom_blocks" / "minimax_h3"
MATMUL_MARKERS = ("gemm", "cutlass", "xmma", "gemv", "sm80_", "sm86_", "ampere_", "cublas")
ATTENTION_MARKERS = ("flash", "fmha", "attention", "attn", "softmax")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="MiniMaxAI/MiniMax-H3")
    parser.add_argument("--block", type=int, default=10)
    parser.add_argument("--rows", type=int, default=15828, help="Packed sequence length (864x480, 124 frames).")
    parser.add_argument("--backends", default="native,flash",
                        help="Comma-separated Diffusers attention backends to measure.")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--compile", action="store_true", help="Also time torch.compile(block).")
    parser.add_argument("--rotary-without-concat", action="store_true",
                        help="Use the in-place RoPE path of the recipe (exact).")
    parser.add_argument("--output", type=Path, required=True, help="JSON report path.")
    return parser.parse_args(argv)


def kernel_category(name):
    lowered = name.lower()
    if any(marker in lowered for marker in ATTENTION_MARKERS):
        return "attention"
    if any(marker in lowered for marker in MATMUL_MARKERS):
        return "matmul"
    return "other"


def load_block(module, model_path, block_index, device):
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    config = module.MiniMaxH3Transformer3DModel.load_config(model_path, subfolder="transformer",
                                                             local_files_only=True)
    block = module.MiniMaxH3TransformerBlock(
        hidden_size=config["hidden_size"], num_attention_heads=config["num_attention_heads"],
        attention_head_dim=config["attention_head_dim"], ffn_dim=config["ffn_dim"],
        time_embed_dim=config["time_embed_dim"], norm_eps=config["norm_eps"], qk_norm_eps=config["qk_norm_eps"],
        adaln_projection=False)
    index_path = hf_hub_download(model_path, "transformer/diffusion_pytorch_model.safetensors.index.json",
                                 local_files_only=True)
    weight_map = json.loads(Path(index_path).read_text(encoding="utf-8"))["weight_map"]
    prefix = f"transformer_blocks.{block_index}."
    state = {}
    for shard in sorted({file for key, file in weight_map.items() if key.startswith(prefix)}):
        with safe_open(str(Path(index_path).parent / shard), framework="pt") as handle:
            for key in handle.keys():  # noqa: SIM118 - safe_open handles are not mappings
                if key.startswith(prefix) and ".adaln_proj." not in key:
                    state[key[len(prefix):]] = handle.get_tensor(key)
    missing, unexpected = block.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Block {block_index} weights: missing {missing}, unexpected {unexpected}")
    return block.to(device=device, dtype=torch.bfloat16).eval(), config


def make_inputs(module, config, rows, device):
    import torch

    generator = torch.Generator().manual_seed(0)
    hidden = config["hidden_size"]
    hidden_states = torch.randn(1, rows, hidden, generator=generator).to(device, torch.bfloat16)
    table_rows = 2 * module.MINIMAX_H3_MODALITY_NUM
    modulation = tuple((torch.randn(table_rows, hidden, generator=generator) * 0.1).to(device, torch.bfloat16)
                       for _ in range(6))
    adaln_indices = torch.randint(0, table_rows, (rows,), generator=generator).to(device)
    positions = torch.stack([torch.randint(0, 32, (rows,), generator=generator),
                             torch.randint(0, 30, (rows,), generator=generator),
                             torch.randint(0, 54, (rows,), generator=generator)], dim=-1).to(device)
    rope = module.MiniMaxH3RotaryPosEmbed(rope_freq_dim=config["rope_freq_dim"],
                                          rope_theta=config["rope_theta"]).to(device)
    rotary_emb = rope(positions)
    return hidden_states, adaln_indices, rotary_emb, modulation


def timed(fn, iterations):
    import torch

    times = []
    for _ in range(iterations):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / 1000.0)
    return statistics.median(times), times


def profile_kernels(fn):
    import torch
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        fn()
        torch.cuda.synchronize()
    totals, kernels = {"matmul": 0.0, "attention": 0.0, "other": 0.0}, []
    for event in trace.key_averages():
        device_us = getattr(event, "self_device_time_total", 0) or getattr(event, "self_cuda_time_total", 0)
        if device_us <= 0:
            continue
        category = kernel_category(event.key)
        totals[category] += device_us / 1e6
        kernels.append({"name": event.key[:120], "category": category, "seconds": device_us / 1e6,
                        "count": event.count})
    kernels.sort(key=lambda item: item["seconds"], reverse=True)
    total = sum(totals.values())
    return {"seconds": totals, "share": {key: value / total for key, value in totals.items()} if total else {},
            "kernel_seconds_total": total, "top_kernels": kernels[:25]}


def main(argv=None):
    args = parse_args(argv)
    import importlib

    import torch
    from diffusers import ModularPipelineBlocks
    from diffusers.models.attention_dispatch import attention_backend

    ModularPipelineBlocks.from_pretrained(str(BLOCKS), trust_remote_code=True)
    module = importlib.import_module("diffusers_modules.local.transformer_minimax_h3")
    device = torch.device("cuda:0")
    block, config = load_block(module, args.model_path, args.block, device)
    if args.rotary_without_concat:
        block.attn.processor.rotary_without_concat = True
    hidden_states, adaln_indices, rotary_emb, modulation = make_inputs(module, config, args.rows, device)
    report = {"schema": "minimax_h3_block_kernel_profile_v1", "block": args.block, "rows": args.rows,
              "rotary_without_concat": args.rotary_without_concat, "torch": torch.__version__,
              "device": torch.cuda.get_device_name(device), "backends": {}}

    def run(target):
        with torch.no_grad():
            return target(hidden_states, None, adaln_indices, rotary_emb, modulation=modulation)

    for backend in args.backends.split(","):
        record = {}
        with attention_backend(backend):
            run(block)  # warm-up
            reference = run(block)
            record["eager_median_sec"], record["eager_sec"] = timed(lambda: run(block), args.iterations)
            record["eager_kernels"] = profile_kernels(lambda: run(block))
            if args.compile:
                torch._dynamo.reset()
                compiled = torch.compile(block)
                for _ in range(3):
                    run(compiled)  # compile and warm up
                observed = run(compiled)
                difference = (observed.float() - reference.float()).abs()
                record["compiled_max_abs_difference"] = difference.max().item()
                record["compiled_relative_rms_difference"] = (
                    difference.square().mean().sqrt() / reference.float().square().mean().sqrt()).item()
                record["compiled_median_sec"], record["compiled_sec"] = timed(lambda c=compiled: run(c), args.iterations)
                record["compiled_kernels"] = profile_kernels(lambda c=compiled: run(c))
                record["compile_speedup"] = record["eager_median_sec"] / record["compiled_median_sec"]
        record["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
        report["backends"][backend] = record
        summary = {key: value for key, value in record.items()
                   if key.endswith(("median_sec", "speedup", "difference"))}
        print(backend, json.dumps(summary), json.dumps(record["eager_kernels"]["share"]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {args.output}", flush=True)


if __name__ == "__main__":
    main()
