"""MiniMax-H3 inference without the AdaLN projections, from the unchanged checkpoint, is exact (CPU only).

A tiny original-format checkpoint is written once and read two ways: `MiniMaxH3SplitAdaLNTransformer3DModel` loads
it without `adaln_proj`, and `MiniMaxH3AdaLNProjections` loads only the AdaLN tensors from the same folder. Neither
load warns, and forwards with tables precomputed from the projections are bitwise identical to the original model's.
The text encoder is cut by the custom-block repository's `tools/cut_text_encoder.py`.
"""

import importlib
import importlib.util
import json
import logging
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "modular_diffusers" / "custom_blocks" / "minimax_h3"

pytestmark = pytest.mark.skipif(not (BLOCKS / "tools" / "cut_text_encoder.py").is_file(),
                                reason="the ignored minimax_h3 custom-block clone is not present")


@pytest.fixture
def transformer_module(monkeypatch):
    import torch
    from diffusers import ModularPipelineBlocks

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("CPU tests must not initialize CUDA"))
    ModularPipelineBlocks.from_pretrained(str(BLOCKS), trust_remote_code=True)
    return importlib.import_module("diffusers_modules.local.transformer_minimax_h3")


@pytest.fixture
def cut_tool():
    spec = importlib.util.spec_from_file_location("minimax_cut_text_encoder", BLOCKS / "tools" / "cut_text_encoder.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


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
def checkpoint(transformer_module, tmp_path):
    original = tiny_original(transformer_module)
    folder = tmp_path / "transformer"
    original.save_pretrained(folder, max_shard_size="200KB")  # several shards, like the release
    assert len(list(folder.glob("*.safetensors"))) > 1
    return original, folder


def warnings_of(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]


def test_both_parts_load_from_the_original_checkpoint_without_warnings(transformer_module, checkpoint, caplog):
    original, folder = checkpoint
    caplog.set_level(logging.WARNING)
    model = transformer_module.MiniMaxH3SplitAdaLNTransformer3DModel.from_pretrained(folder)
    projections = transformer_module.MiniMaxH3AdaLNProjections.from_pretrained(folder)
    assert not warnings_of(caplog)
    every = set(original.state_dict())
    adaln = {key for key in every if ".adaln_proj." in key}
    assert set(model.state_dict()) == every - adaln
    assert set(projections.state_dict()) == adaln | {key for key in every if key.startswith("time_embedder.")}
    projections.check_matches(model)


def test_inference_without_adaln_is_bitwise_identical(transformer_module, checkpoint):
    import torch

    original, folder = checkpoint
    timestep = torch.tensor([0.25, 0.75])
    with torch.no_grad():
        expected = original(**packed_inputs(timestep))
    model = transformer_module.MiniMaxH3SplitAdaLNTransformer3DModel.from_pretrained(folder).eval()
    projections = transformer_module.MiniMaxH3AdaLNProjections.from_pretrained(folder)
    with pytest.raises(ValueError, match="stores its AdaLN projections separately"):
        model.precompute_adaln_modulation([timestep], "cpu")
    model.precompute_adaln_modulation([timestep], "cpu", projections=projections)
    with torch.no_grad():
        assert all(torch.equal(a, b) for a, b in zip(model(**packed_inputs(timestep)), expected))


def test_the_original_class_still_trains_from_the_same_checkpoint(transformer_module, checkpoint, caplog):
    original, folder = checkpoint
    caplog.set_level(logging.WARNING)
    reloaded = transformer_module.MiniMaxH3Transformer3DModel.from_pretrained(folder)
    assert not warnings_of(caplog)
    assert all(block.adaln_proj is not None for block in reloaded.transformer_blocks)
    assert set(reloaded.state_dict()) == set(original.state_dict())


def test_missing_non_adaln_keys_are_still_reported(transformer_module, checkpoint, tmp_path, caplog):
    """Silencing the AdaLN keys must not hide a genuinely incomplete checkpoint."""
    from safetensors.torch import load_file, save_file

    _, folder = checkpoint
    damaged = tmp_path / "damaged"
    damaged.mkdir()
    (damaged / "config.json").write_text((folder / "config.json").read_text())
    tensors = {}
    for shard in folder.glob("*.safetensors"):
        tensors.update(load_file(shard))
    del tensors["proj_out.weight"]
    save_file(tensors, damaged / "diffusion_pytorch_model.safetensors")
    caplog.set_level(logging.WARNING)
    transformer_module.MiniMaxH3SplitAdaLNTransformer3DModel.from_pretrained(damaged)
    assert any("proj_out.weight" in message for message in warnings_of(caplog)), warnings_of(caplog)


def tiny_conditioner():
    import torch
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    torch.manual_seed(0)
    config = Qwen3VLConfig(
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, vocab_size=128, max_position_embeddings=256,
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3], "mrope_interleaved": True}),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           deepstack_visual_indexes=[0]),
        tie_word_embeddings=False,
    )
    return Qwen3VLForConditionalGeneration(config).eval()


def test_cut_text_encoder_loads_without_warnings_and_is_exact(cut_tool, tmp_path, caplog):
    import torch
    from transformers import Qwen3VLForConditionalGeneration
    from transformers.utils import logging as hf_logging

    encoder = tiny_conditioner()
    source = tmp_path / "text_encoder"
    encoder.save_pretrained(source, max_shard_size="300KB")
    (source / "tokenizer_config.json").write_text("{}")
    output = tmp_path / "cut"
    assert cut_tool.main(["--source", str(source), "--output", str(output), "--read-layer", "3",
                          "--shard-size-gb", "0.0003"]) == 0
    manifest = json.loads((output / "cut_manifest.json").read_text())
    assert manifest["kept_decoder_layers"] == 4 and manifest["weights"]["verified"]
    assert (output / "tokenizer_config.json").is_file()

    input_ids = torch.tensor([[3, 17, 42, 5, 99, 7, 11]])
    inputs = dict(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                  mm_token_type_ids=torch.zeros_like(input_ids), use_cache=False, output_hidden_states=True)
    with torch.no_grad():
        expected = encoder.model(**inputs).hidden_states[3]
    hf_logging.enable_propagation()
    caplog.set_level(logging.WARNING)
    cut = Qwen3VLForConditionalGeneration.from_pretrained(output).eval()
    assert not warnings_of(caplog)
    assert len(cut.model.language_model.layers) == 4
    with torch.no_grad():
        assert torch.equal(cut.model(**inputs).hidden_states[3], expected)


def test_the_cut_tool_refuses_a_non_empty_output(cut_tool, tmp_path):
    source = tmp_path / "text_encoder"
    tiny_conditioner().save_pretrained(source)
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "keep.txt").write_text("user file")
    with pytest.raises(SystemExit):
        cut_tool.main(["--source", str(source), "--output", str(tmp_path / "busy"), "--read-layer", "3"])
    assert (tmp_path / "busy" / "keep.txt").read_text() == "user file"
