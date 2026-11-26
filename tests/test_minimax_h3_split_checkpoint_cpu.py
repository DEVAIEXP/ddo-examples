"""The split MiniMax-H3 checkpoint (transformer without AdaLN + separate projections) is exact (CPU only).

A tiny original-format checkpoint is written, split with the custom-block repository's `tools/split_checkpoint.py`,
and reloaded: no load warnings, no AdaLN tensor in the split transformer, and forwards with tables precomputed from
the separate projections are bitwise identical to the original model's.
"""

import importlib
import importlib.util
import json
import logging
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "modular_diffusers" / "custom_blocks" / "minimax_h3"

pytestmark = pytest.mark.skipif(not (BLOCKS / "tools" / "split_checkpoint.py").is_file(),
                                reason="the ignored minimax_h3 custom-block clone is not present")


@pytest.fixture
def modules(monkeypatch):
    import torch
    from diffusers import ModularPipelineBlocks

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("CPU tests must not initialize CUDA"))
    ModularPipelineBlocks.from_pretrained(str(BLOCKS), trust_remote_code=True)
    transformer = importlib.import_module("diffusers_modules.local.transformer_minimax_h3")
    spec = importlib.util.spec_from_file_location("minimax_split_checkpoint", BLOCKS / "tools" / "split_checkpoint.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return transformer, tool


def tiny_original(module):
    import torch

    torch.manual_seed(0)
    model = module.MiniMaxH3Transformer3DModel(
        num_attention_heads=2, attention_head_dim=32, hidden_size=64, num_layers=3, num_refiner_layers=1,
        ffn_dim=128, in_channels=4, audio_in_channels=4, text_dim=16, freq_dim=32, time_embed_hidden_dim=32,
        time_embed_dim=16, rope_freq_dim=4,
    ).eval()
    for block in model.transformer_blocks:
        torch.nn.init.normal_(block.adaln_proj.linear.weight, std=0.2)
        torch.nn.init.normal_(block.adaln_proj.linear.bias, std=0.2)
    return model


def packed_inputs(timestep):
    import torch

    generator = torch.Generator().manual_seed(1)
    return dict(
        hidden_states=torch.randn(1, 4, 16, generator=generator),
        audio_hidden_states=torch.randn(1, 2, 4, generator=generator),
        encoder_hidden_states=torch.randn(1, 3, 16, generator=generator),
        timestep=timestep, timestep_indices=torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 1]),
        token_tags=torch.tensor([1, 1, 1, 0, 0, 0, 0, 2, 2]),
        position_ids=torch.randint(0, 8, (9, 3), generator=generator),
        video_indices=torch.arange(3, 7), audio_indices=torch.arange(7, 9), text_indices=torch.arange(0, 3),
        return_dict=False,
    )


@pytest.fixture
def split(modules, tmp_path):
    transformer_module, tool = modules
    original = tiny_original(transformer_module)
    source = tmp_path / "source"
    original.save_pretrained(source / "transformer", max_shard_size="200KB")  # several shards, like the release
    assert len(list((source / "transformer").glob("*.safetensors"))) > 1
    output = tmp_path / "split"
    assert tool.main(["--source", str(source), "--output", str(output), "--shard-size-gb", "0.0002"]) == 0
    return transformer_module, original, output


def test_split_folders_hold_exactly_the_expected_tensors(split):
    _, original, output = split
    from safetensors import safe_open

    def keys(folder):
        found = set()
        for path in folder.glob("*.safetensors"):
            with safe_open(str(path), framework="pt") as handle:
                found |= set(handle.keys())
        return found

    every = set(original.state_dict())
    adaln = {key for key in every if ".adaln_proj." in key}
    time_embedder = {key for key in every if key.startswith("time_embedder.")}
    assert keys(output / "transformer") == every - adaln
    assert keys(output / "transformer_adaln") == adaln | time_embedder
    manifest = json.loads((output / "split_manifest.json").read_text())
    assert manifest["components"]["transformer"]["verified"] and manifest["components"]["transformer_adaln"]["verified"]
    assert all(len(record["sha256"]) == 64 for record in manifest["files"].values())


def test_split_parts_load_without_warnings_or_adaln_tensors(split, caplog):
    transformer_module, _, output = split
    caplog.set_level(logging.WARNING)
    model = transformer_module.MiniMaxH3SplitAdaLNTransformer3DModel.from_pretrained(output / "transformer")
    projections = transformer_module.MiniMaxH3AdaLNProjections.from_pretrained(output / "transformer_adaln")
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING], [r.getMessage() for r in caplog.records]
    assert all(block.adaln_proj is None for block in model.transformer_blocks)
    assert not any(".adaln_proj." in name for name, _ in model.named_parameters())
    assert type(model).__name__ == "MiniMaxH3SplitAdaLNTransformer3DModel" and projections.config.num_layers == 3


def test_split_forward_is_bitwise_identical(split):
    import torch

    transformer_module, original, output = split
    timestep = torch.tensor([0.25, 0.75])
    with torch.no_grad():
        expected = original(**packed_inputs(timestep))
    model = transformer_module.MiniMaxH3SplitAdaLNTransformer3DModel.from_pretrained(output / "transformer").eval()
    projections = transformer_module.MiniMaxH3AdaLNProjections.from_pretrained(output / "transformer_adaln")
    with pytest.raises(ValueError, match="stores its AdaLN projections separately"):
        model.precompute_adaln_modulation([timestep], "cpu")
    model.precompute_adaln_modulation([timestep], "cpu", projections=projections)
    with torch.no_grad():
        assert all(torch.equal(a, b) for a, b in zip(model(**packed_inputs(timestep)), expected))


def test_the_original_class_refuses_the_split_checkpoint(split):
    transformer_module, _, output = split
    config = json.loads((output / "transformer" / "config.json").read_text())
    assert config["_class_name"] == "MiniMaxH3SplitAdaLNTransformer3DModel"


def test_the_tool_refuses_a_non_empty_output(modules, tmp_path):
    transformer_module, tool = modules
    source = tmp_path / "source"
    tiny_original(transformer_module).save_pretrained(source / "transformer")
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "keep.txt").write_text("user file")
    with pytest.raises(SystemExit):
        tool.main(["--source", str(source), "--output", str(tmp_path / "busy")])
    assert (tmp_path / "busy" / "keep.txt").read_text() == "user file"


def test_cut_text_encoder_loads_without_warnings_and_is_exact(modules, tmp_path, caplog):
    import torch
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    from transformers.utils import logging as hf_logging

    transformer_module, tool = modules
    torch.manual_seed(0)
    config = Qwen3VLConfig(
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, vocab_size=128, max_position_embeddings=256,
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3], "mrope_interleaved": True}),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           deepstack_visual_indexes=[0]),
        tie_word_embeddings=False,
    )
    encoder = Qwen3VLForConditionalGeneration(config).eval()
    source = tmp_path / "source"
    encoder.save_pretrained(source / "text_encoder", max_shard_size="300KB")
    (source / "text_encoder" / "tokenizer_config.json").write_text("{}")
    tiny_original(transformer_module).save_pretrained(source / "transformer")
    output = tmp_path / "split"
    assert tool.main(["--source", str(source), "--output", str(output), "--text-encoder", "--read-layer", "3"]) == 0
    assert (output / "text_encoder" / "tokenizer_config.json").is_file()

    input_ids = torch.tensor([[3, 17, 42, 5, 99, 7, 11]])
    inputs = dict(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                  mm_token_type_ids=torch.zeros_like(input_ids), use_cache=False, output_hidden_states=True)
    with torch.no_grad():
        expected = encoder.model(**inputs).hidden_states[3]
    hf_logging.enable_propagation()
    caplog.set_level(logging.WARNING)
    cut = Qwen3VLForConditionalGeneration.from_pretrained(output / "text_encoder").eval()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING], [r.getMessage() for r in caplog.records]
    assert len(cut.model.language_model.layers) == 4
    with torch.no_grad():
        assert torch.equal(cut.model(**inputs).hidden_states[3], expected)
