"""Cutting the Qwen3-VL conditioner after the read layer keeps MiniMax-H3's conditioning exact (CPU only)."""

import copy
import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "modular_diffusers" / "custom_blocks" / "minimax_h3"

pytestmark = pytest.mark.skipif(not (BLOCKS / "modular_config.json").is_file(),
                                reason="the ignored minimax_h3 custom-block clone is not present")


@pytest.fixture
def encoders(monkeypatch):
    import torch
    from diffusers import ModularPipelineBlocks

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("CPU tests must not initialize CUDA"))
    ModularPipelineBlocks.from_pretrained(str(BLOCKS), trust_remote_code=True)
    return importlib.import_module("diffusers_modules.local.encoders")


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
    )
    return Qwen3VLForConditionalGeneration(config).eval()


def hidden_state(model, layer):
    import torch

    input_ids = torch.tensor([[3, 17, 42, 5, 99, 7, 11]])
    with torch.no_grad():
        outputs = model.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                              mm_token_type_ids=torch.zeros_like(input_ids), use_cache=False,
                              output_hidden_states=True)
    return outputs.hidden_states[layer]


def test_cutting_after_the_read_layer_is_bitwise_exact(encoders):
    import torch

    model = tiny_conditioner()
    layer = 3
    expected = hidden_state(model, layer)
    cut = copy.deepcopy(model)
    per_layer = sum(p.numel() for p in cut.model.language_model.layers[0].parameters())
    assert encoders.truncate_text_encoder_layers(cut, layer) == per_layer * (6 - (layer + 1))
    assert len(cut.model.language_model.layers) == layer + 1
    assert cut.config.text_config.num_hidden_layers == layer + 1
    assert torch.equal(hidden_state(cut, layer), expected)


def test_cutting_at_the_read_layer_would_return_the_post_norm_state(encoders):
    """Why the helper keeps one layer more than the read index."""
    import torch

    model = tiny_conditioner()
    expected = hidden_state(model, 3)
    too_short = copy.deepcopy(model)
    too_short.model.language_model.layers = too_short.model.language_model.layers[:3]
    too_short.config.text_config.num_hidden_layers = 3
    assert not torch.equal(hidden_state(too_short, 3), expected)


def test_cutting_is_a_no_op_when_nothing_is_left_to_remove(encoders):
    model = tiny_conditioner()
    assert encoders.truncate_text_encoder_layers(model, 5) == 0
    assert len(model.model.language_model.layers) == 6
