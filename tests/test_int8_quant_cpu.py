"""INT8 W8A8 group-128 ConvRot conversion and loading with the generic kernels.int8_quant module (CPU only).

Generic checks use a plain module; the integration checks convert a tiny MiniMax-H3 checkpoint with the MiniMax
target patterns and load it through `int8_model_class` around the unchanged custom-block class. The Triton kernels
need CUDA, so CPU forwards replace `int8_linear_g128` with `reference_int8_linear_g128`, a plain PyTorch statement of
the same scheme; the GPU kernels are checked against it by the activation interpreter test and the GPU gates.
"""

import importlib
import importlib.util
import json
import logging
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "modular_diffusers" / "custom_blocks" / "minimax_h3"
LINEARS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")

pytestmark = pytest.mark.skipif(importlib.util.find_spec("triton") is None,
                                reason="Triton (the kernels extra) is not installed")
needs_blocks = pytest.mark.skipif(not (BLOCKS / "modular_config.json").is_file(),
                                  reason="the ignored minimax_h3 custom-block clone is not present")


def reference_int8_linear_g128(x, weight, weight_scale, bias=None):
    """The scheme in plain PyTorch: rotate each 256-column activation group, quantize per row and 128 columns,
    multiply the dequantized operands (the rotation is orthonormal, so it cancels in the product)."""
    import torch

    from kernels.int8_quant.triton_g128 import GROUP, ROTATION, regular_hadamard

    x_2d = x.reshape(-1, x.shape[-1]).float()
    rotated = (x_2d.reshape(x_2d.shape[0], -1, ROTATION) @ regular_hadamard()).reshape(x_2d.shape[0], -1, GROUP)
    scale = rotated.abs().amax(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny) / 127
    activation = ((rotated / scale).round().clamp(-127, 127) * scale).reshape(x_2d.shape)
    dequantized = (weight.float().reshape(weight.shape[0], -1, GROUP) * weight_scale.unsqueeze(-1)).reshape(
        weight.shape)
    out = activation @ dequantized.T
    if bias is not None:
        out = out + bias.float()
    return out.reshape(*x.shape[:-1], weight.shape[0]).to(x.dtype)


@pytest.fixture
def cpu_kernel(monkeypatch):
    monkeypatch.setattr("kernels.int8_quant.triton_g128.int8_linear_g128", reference_int8_linear_g128)


def test_int8_linear_is_close_to_the_float_linear(cpu_kernel):
    import torch

    from kernels.int8_quant import Int8Linear
    from kernels.int8_quant.triton_g128 import quantize_weight_g128

    torch.manual_seed(0)
    weight = torch.randn(64, 512) * 0.05
    x = torch.randn(8, 512).to(torch.bfloat16)
    layer = Int8Linear(512, 64)
    values, scales = quantize_weight_g128(weight)
    layer.weight.data.copy_(values)
    layer.weight_scale.data.copy_(scales)
    reference = x.float() @ weight.T
    assert ((layer(x).float() - reference).norm() / reference.norm()).item() < 0.03
    with pytest.raises(ValueError):
        Int8Linear(300, 8)


def test_replace_linears_matches_full_names_only():
    import torch

    from kernels.int8_quant import Int8Linear, replace_linears

    model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.Sequential(torch.nn.Linear(256, 256)))
    assert replace_linears(model, [r"1\.0"]) == ["1.0"]
    assert type(model[0]) is torch.nn.Linear and isinstance(model[1][0], Int8Linear)
    assert model[1][0].bias is not None and model[1][0].weight.dtype == torch.int8
    assert tuple(model[1][0].weight_scale.shape) == (256, 2)
    with pytest.raises(ValueError):
        replace_linears(model, [r"absent"])


@pytest.fixture
def transformer_module(monkeypatch):
    import torch
    from diffusers import ModularPipelineBlocks

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("CPU tests must not initialize CUDA"))
    ModularPipelineBlocks.from_pretrained(str(BLOCKS), trust_remote_code=True)
    return importlib.import_module("diffusers_modules.local.transformer_minimax_h3")


@pytest.fixture
def checkpoints(transformer_module, tmp_path):
    import torch

    from kernels.int8_quant import convert_checkpoint
    from scripts.minimax_h3.convert_int8_transformer import INT8_EXCLUDE, INT8_TARGETS

    torch.manual_seed(0)
    original = transformer_module.MiniMaxH3Transformer3DModel(
        num_attention_heads=2, attention_head_dim=128, hidden_size=256, num_layers=2, num_refiner_layers=1,
        ffn_dim=256, in_channels=4, audio_in_channels=4, text_dim=16, freq_dim=32, time_embed_hidden_dim=32,
        time_embed_dim=16, rope_freq_dim=4,
    ).eval()
    for block in original.transformer_blocks:
        torch.nn.init.normal_(block.adaln_proj.linear.weight, std=0.2)
        torch.nn.init.normal_(block.adaln_proj.linear.bias, std=0.2)
    source = tmp_path / "snapshot" / "transformer"
    original.save_pretrained(source, max_shard_size="400KB")
    output = tmp_path / "int8" / "transformer"
    record = convert_checkpoint(source, output, INT8_TARGETS, exclude=INT8_EXCLUDE, shard_bytes=1 << 20,
                                notice="notice\n", log=lambda message: None)
    return source, output, record


def packed_inputs(timestep, dtype):
    import torch

    generator = torch.Generator().manual_seed(1)
    return dict(
        hidden_states=torch.randn(1, 4, 16, generator=generator).to(dtype),
        audio_hidden_states=torch.randn(1, 2, 4, generator=generator).to(dtype),
        encoder_hidden_states=torch.randn(1, 3, 16, generator=generator).to(dtype),
        timestep=timestep, timestep_indices=torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 1]),
        token_tags=torch.tensor([1, 1, 1, 0, 0, 0, 0, 2, 2]),
        position_ids=torch.randint(0, 8, (9, 3), generator=generator),
        video_indices=torch.arange(3, 7), audio_indices=torch.arange(7, 9), text_indices=torch.arange(0, 3),
        return_dict=False,
    )


@needs_blocks
def test_conversion_writes_int8_linears_scales_and_the_record(checkpoints):
    import torch
    from safetensors import safe_open

    from kernels.int8_quant import read_conversion

    source, output, record = checkpoints
    index = json.loads((output / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    original = json.loads((source / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    assert record["counts"]["quantized"] == 12 and record["shards"] > 1
    assert record["group_size"] == 128 and record["backend"] == "triton_g128" and record["convrot_groupsize"] == 256
    expected = {key for key in original if ".adaln_proj." not in key}
    expected |= {f"transformer_blocks.{i}.{name}.weight_scale" for i in range(2) for name in LINEARS}
    assert set(index) == expected
    with safe_open(str(output / index["transformer_blocks.1.ff.net.2.weight"]), framework="pt") as handle:
        assert handle.get_tensor("transformer_blocks.1.ff.net.2.weight").dtype == torch.int8
        assert json.loads(handle.metadata()["ddo_int8"])["group_size"] == 128
    assert read_conversion(output)["format"] == "ddo_int8_w8a8_v1"
    assert (output / "NOTICE.txt").read_text() == "notice\n"
    assert (output / "config.json").read_text() == (source / "config.json").read_text()


@needs_blocks
def test_read_conversion_refuses_per_channel_records(checkpoints, tmp_path):
    from kernels.int8_quant import CONVERSION_FILE, read_conversion

    _, output, record = checkpoints
    old = tmp_path / "per_channel"
    old.mkdir()
    (old / CONVERSION_FILE).write_text(json.dumps({**record, "group_size": 0}))
    with pytest.raises(ValueError, match="per-channel"):
        read_conversion(old)
    (old / CONVERSION_FILE).write_text(json.dumps({key: value for key, value in record.items() if key != "group_size"}))
    with pytest.raises(ValueError):
        read_conversion(old)


@needs_blocks
def test_conversion_refuses_a_non_empty_output(checkpoints):
    from kernels.int8_quant import convert_checkpoint

    source, output, record = checkpoints
    with pytest.raises(FileExistsError):
        convert_checkpoint(source, output, record["targets"], log=lambda message: None)


@needs_blocks
def test_unchanged_model_class_loads_int8_and_stays_close_to_bfloat16(transformer_module, checkpoints, caplog,
                                                                     cpu_kernel):
    import torch

    from kernels.int8_quant import Int8Linear, int8_model_class

    source, output, record = checkpoints
    base = transformer_module.MiniMaxH3SplitAdaLNTransformer3DModel
    model_class = int8_model_class(base, record["targets"])
    assert not hasattr(base, "_int8_targets")  # the custom-block class itself is untouched
    caplog.set_level(logging.WARNING)
    model = model_class.from_pretrained(output, torch_dtype=torch.bfloat16).eval()
    assert not [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(model._int8_replaced_linears) == 12
    block = model.transformer_blocks[0]
    assert isinstance(block.attn.to_out[0], Int8Linear) and isinstance(block.ff.net[0].proj, Int8Linear)
    assert block.ff.net[2].weight.dtype == torch.int8 and block.ff.net[2].weight_scale.dtype == torch.float32
    assert tuple(block.ff.net[2].weight_scale.shape) == (256, 256 // 128)
    assert type(model.token_refiner.refiner_blocks[0].attn.to_q) is torch.nn.Linear
    assert model.dtype == torch.bfloat16 and model.block_dtype() == torch.bfloat16

    reference = base.from_pretrained(source, torch_dtype=torch.bfloat16).eval()
    projections = transformer_module.MiniMaxH3AdaLNProjections.from_pretrained(source, torch_dtype=torch.bfloat16)
    timestep = torch.tensor([0.25, 0.75])
    reference.precompute_adaln_modulation([timestep], "cpu", projections=projections)
    model.precompute_adaln_modulation([timestep], "cpu", projections=projections)
    with torch.no_grad():
        expected = reference(**packed_inputs(timestep, torch.bfloat16))
        actual = model(**packed_inputs(timestep, torch.bfloat16))
    for a, b in zip(actual, expected):
        relative = ((a.float() - b.float()).norm() / b.float().norm()).item()
        assert 0 < relative < 0.1, relative


def test_group128_weight_quantization_is_per_group_symmetric_after_the_rotation():
    import torch

    from kernels.int8_quant.triton_g128 import GROUP, quantize_weight_g128, regular_hadamard

    h = regular_hadamard()
    assert torch.allclose(h @ h.T, torch.eye(256), atol=1e-6) and torch.equal(h, h.T)
    generator = torch.Generator().manual_seed(9)
    weight = (torch.randn(96, 512, generator=generator) * 0.05).to(torch.bfloat16)
    values, scales = quantize_weight_g128(weight, chunk_rows=40)
    assert values.dtype == torch.int8 and scales.shape == (96, 512 // GROUP)
    dequantized = (values.float().reshape(96, -1, GROUP) * scales.unsqueeze(-1)).reshape(96, 512)
    rotated = (weight.float().reshape(96, -1, 256) @ h).reshape(96, -1, GROUP)
    scale = rotated.abs().amax(-1, keepdim=True) / 127
    expected = ((rotated / scale).round().clamp(-127, 127) * scale).reshape(96, 512)
    assert torch.allclose(dequantized, expected, atol=1e-6)
    with pytest.raises(ValueError):
        quantize_weight_g128(torch.randn(4, 300))


_INTERPRETED_ACTIVATION_CHECK = """
import torch, triton
from kernels.int8_quant import triton_g128 as g
torch.manual_seed(0)
# The interpreter computes bfloat16 tl.dot incorrectly, so the check passes a float32 Hadamard (production uses the
# exact bfloat16 one; the GPU gate checks that product). It still covers indexing, the row loop, scales and rounding.
h = g.regular_hadamard(64).contiguous()
for m, k, rows_per_program, block_m in ((37, 768, 64, 16), (16, 256, 512, 32), (5, 5376, 32, 16)):
    x = (torch.randn(m, k) * torch.linspace(0.1, 8, k)).to(torch.bfloat16)
    x[min(3, m - 1), 5] = 900.0
    x[0] = 0
    q = torch.empty(m, k, dtype=torch.int8)
    s = torch.empty(m, k // 128)
    g._quantize_activation_kernel[(triton.cdiv(m, rows_per_program), k // 256)](
        x, h, q, s, m, x.stride(0), q.stride(0), s.stride(0), ROWS_PER_PROGRAM=rows_per_program, BLOCK_M=block_m)
    rotated = (x.float().reshape(m, -1, 256) @ g.regular_hadamard(256)).reshape(m, -1, 128)
    scale = rotated.abs().amax(-1).clamp_min(torch.finfo(torch.float32).tiny) / 127
    expected = (rotated / scale[..., None]).round().clamp(-127, 127).to(torch.int8).reshape(m, k)
    assert (q.int() - expected.int()).abs().max() <= 1 and (q != expected).float().mean() < 1e-3, (m, k)
    assert torch.allclose(s, scale, rtol=1e-5, atol=0), (m, k)
print("ok")
"""


def test_activation_quantizer_matches_the_dense_rotation_in_the_triton_interpreter():
    """The Triton kernel (run by the Triton interpreter on the CPU) rotates by H4 (x) H64 over its rows and must
    match the dense 256 x 256 rotation (at most a +-1 flip from summation order), including a zero row, an outlier, row tails
    and several rows per program."""
    import os
    import subprocess
    import sys

    pytest.importorskip("triton")
    environment = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": "-1"}
    result = subprocess.run([sys.executable, "-B", "-c", _INTERPRETED_ACTIVATION_CHECK], cwd=ROOT, env=environment,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0 and result.stdout.strip().endswith("ok"), result.stderr[-2000:]


def test_converter_writes_the_selected_transformer_subfolder(tmp_path, monkeypatch):
    """`--subfolder transformer_ref` reads and writes the ref2va transformer in the original layout."""
    import json

    from scripts.minimax_h3 import convert_int8_transformer as converter

    source = tmp_path / "model" / "transformer_ref"
    source.mkdir(parents=True)
    (source / "config.json").write_text(json.dumps({"num_layers": 2}))
    calls = {}

    def fake_convert(source_folder, output_folder, targets, **kwargs):
        calls.update(source=source_folder, output=output_folder, provenance=kwargs["provenance"])
        assert "notice" not in kwargs  # the distribution files go to the output root, not per subfolder
        output_folder.mkdir(parents=True)
        return {"counts": {"quantized": 12}}

    monkeypatch.setattr("kernels.int8_quant.convert_checkpoint", fake_convert)
    argv = ["--model-path", str(tmp_path / "model"), "--output", str(tmp_path / "out"),
            "--subfolder", "transformer_ref"]
    with pytest.raises(SystemExit):  # the agreement must accompany the converted weights
        converter.main(argv)
    (tmp_path / "model" / "LICENSE").write_text("MiniMax H3 COMMUNITY LICENSE AGREEMENT\n", encoding="utf-8")
    assert converter.main(argv) == 0
    assert calls["source"] == source and calls["output"] == tmp_path / "out" / "transformer_ref"
    assert calls["provenance"]["subfolder"] == "transformer_ref"
    assert (tmp_path / "out" / converter.LICENSE_FILE).read_text(encoding="utf-8").startswith("MiniMax H3 COMMUNITY")
    notice = (tmp_path / "out" / "NOTICE").read_text(encoding="utf-8")
    assert notice.splitlines()[0] == ("MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, "
                                      "Copyright © 2026 MiniMax. All Rights Reserved.")
    assert "Model Derivatives" in notice and "128 input columns" in notice and "redistribute" not in notice
    assert converter.source_folder(str(tmp_path / "model"), True) == tmp_path / "model" / "transformer"


def test_converter_records_the_hub_path_instead_of_the_local_cache(tmp_path, monkeypatch):
    """A Hub repository ID is recorded as `<repo>/<subfolder>`, so the shared record holds no local cache path."""
    from scripts.minimax_h3 import convert_int8_transformer as converter

    snapshot = tmp_path / "cache" / "snapshots" / "abc123"
    (snapshot / "transformer").mkdir(parents=True)
    (snapshot / "transformer" / "config.json").write_text(json.dumps({"num_layers": 2}))
    (snapshot / "LICENSE").write_text("MiniMax H3 COMMUNITY LICENSE AGREEMENT\n", encoding="utf-8")
    monkeypatch.setattr(converter, "source_folder", lambda model, local, subfolder: snapshot / subfolder)
    calls = {}

    def fake_convert(source_folder, output_folder, targets, **kwargs):
        calls.update(provenance=kwargs["provenance"])
        output_folder.mkdir(parents=True)
        return {"counts": {"quantized": 12}}

    monkeypatch.setattr("kernels.int8_quant.convert_checkpoint", fake_convert)
    assert converter.main(["--model-path", "MiniMaxAI/MiniMax-H3", "--output", str(tmp_path / "out")]) == 0
    assert calls["provenance"] == {"model": "MiniMaxAI/MiniMax-H3", "snapshot": "abc123", "subfolder": "transformer",
                                   "folder": "MiniMaxAI/MiniMax-H3/transformer"}
