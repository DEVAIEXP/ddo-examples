"""MiniMax-H3 inference without the AdaLN projections, from the unchanged checkpoint, is exact (CPU only).

A tiny original-format checkpoint is written once and read two ways: `MiniMaxH3SplitAdaLNTransformer3DModel` loads
it without `adaln_proj`, and `MiniMaxH3AdaLNProjections` loads only the AdaLN tensors from the same folder. Neither
load warns, and forwards with tables precomputed from the projections are bitwise identical to the original model's.
The text encoder loads only the layers MiniMax-H3 reads from the same original-format checkpoint.
"""

import importlib
import importlib.util
import json
import logging
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "modular_diffusers" / "custom_blocks" / "minimax_h3"

pytestmark = pytest.mark.skipif(not (BLOCKS / "modular_config.json").is_file(),
                                reason="the ignored minimax_h3 custom-block clone is not present")


@pytest.fixture
def transformer_module(monkeypatch):
    import torch
    from diffusers import ModularPipelineBlocks

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("CPU tests must not initialize CUDA"))
    ModularPipelineBlocks.from_pretrained(str(BLOCKS), trust_remote_code=True)
    return importlib.import_module("diffusers_modules.local.transformer_minimax_h3")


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


def encoder_inputs():
    import torch

    input_ids = torch.tensor([[3, 17, 42, 5, 99, 7, 11]])
    return dict(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                mm_token_type_ids=torch.zeros_like(input_ids), use_cache=False, output_hidden_states=True)


def test_text_encoder_loads_only_the_read_layers_from_the_original_checkpoint(transformer_module, tmp_path, caplog):
    import torch
    from transformers.utils import logging as hf_logging

    encoders = importlib.import_module("diffusers_modules.local.encoders")
    original = tiny_conditioner()
    folder = tmp_path / "text_encoder"
    original.save_pretrained(folder, max_shard_size="300KB")
    with torch.no_grad():
        expected = original.model(**encoder_inputs()).hidden_states[3]
    hf_logging.enable_propagation()
    caplog.set_level(logging.WARNING)
    cut = encoders.MiniMaxH3TextEncoder.from_pretrained(folder, read_layer=3).eval()
    assert not warnings_of(caplog)
    assert len(cut.model.language_model.layers) == 4
    names = set(cut.state_dict())
    assert not any(name.startswith(("model.language_model.layers.4.", "model.language_model.layers.5."))
                   for name in names)
    with torch.no_grad():
        assert torch.equal(cut.model(**encoder_inputs()).hidden_states[3], expected)
    # The class attribute used to silence the skipped keys does not leak into later loads.
    assert "_keys_to_ignore_on_load_unexpected" not in encoders.MiniMaxH3TextEncoder.__dict__


def test_text_encoder_still_reports_other_missing_keys(transformer_module, tmp_path, caplog):
    from safetensors.torch import load_file, save_file
    from transformers.utils import logging as hf_logging

    encoders = importlib.import_module("diffusers_modules.local.encoders")
    folder = tmp_path / "text_encoder"
    tiny_conditioner().save_pretrained(folder)
    weights = folder / "model.safetensors"
    tensors = load_file(weights)
    del tensors["model.language_model.layers.1.mlp.down_proj.weight"]
    save_file(tensors, weights, metadata={"format": "pt"})
    hf_logging.enable_propagation()
    caplog.set_level(logging.WARNING)
    encoders.MiniMaxH3TextEncoder.from_pretrained(folder, read_layer=3)
    assert any("layers.1.mlp.down_proj.weight" in message for message in warnings_of(caplog)), warnings_of(caplog)


def prepare_pipeline(transformer_module, folder, cls):
    from diffusers.modular_pipelines import ComponentSpec

    blocks = importlib.import_module("diffusers_modules.local.denoise")
    pipe = blocks.MiniMaxH3PrepareAdaLNStep().init_pipeline()
    transformer = ComponentSpec(name="transformer", type_hint=cls, pretrained_model_name_or_path=str(folder)).load()
    pipe.update_components(transformer=transformer.eval())
    return pipe, transformer


def plan(timestep):
    import torch

    return [(timestep, torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 1]))]


def test_preparation_step_computes_saves_and_reloads_for_the_adaln_free_class(transformer_module, checkpoint, tmp_path):
    import torch

    original, folder = checkpoint
    timestep = torch.tensor([0.25, 0.75])
    with torch.no_grad():
        expected = original(**packed_inputs(timestep))
    table = tmp_path / "tables" / "adaln.safetensors"
    split_cls = transformer_module.MiniMaxH3SplitAdaLNTransformer3DModel

    pipe, first = prepare_pipeline(transformer_module, folder, split_cls)
    report = pipe(row_timestep_plan=plan(timestep), adaln_table_path=str(table), output="adaln_preparation")
    assert report["action"] == "computed_and_saved" and table.is_file() and report["released_parameters"] == 0
    assert pipe(row_timestep_plan=plan(timestep), output="adaln_preparation")["action"] == "cached"

    pipe, second = prepare_pipeline(transformer_module, folder, split_cls)
    report = pipe(row_timestep_plan=plan(timestep), adaln_table_path=str(table), output="adaln_preparation")
    assert report["action"] == "loaded"
    with torch.no_grad():
        assert all(torch.equal(a, b) for a, b in zip(second(**packed_inputs(timestep)), expected))


def test_preparation_step_leaves_the_original_class_alone_unless_asked(transformer_module, checkpoint):
    import torch

    original, folder = checkpoint
    timestep = torch.tensor([0.25, 0.75])
    with torch.no_grad():
        expected = original(**packed_inputs(timestep))
    pipe, model = prepare_pipeline(transformer_module, folder, transformer_module.MiniMaxH3Transformer3DModel)
    assert pipe(row_timestep_plan=plan(timestep), output="adaln_preparation")["action"] == "disabled"
    assert model._adaln_modulation_cache is None and all(b.adaln_proj is not None for b in model.transformer_blocks)
    report = pipe(row_timestep_plan=plan(timestep), precompute_adaln=True, output="adaln_preparation")
    assert report["action"] == "computed" and report["released_parameters"] > 0
    with torch.no_grad():
        assert all(torch.equal(a, b) for a, b in zip(model(**packed_inputs(timestep)), expected))


def test_table_identity_differs_between_partitions(transformer_module, checkpoint):
    import torch

    blocks = importlib.import_module("diffusers_modules.local.denoise")
    original, _ = checkpoint
    other = tiny_original(transformer_module)
    torch.nn.init.normal_(other.norm_out.linear.bias)
    identity = blocks.MiniMaxH3PrepareAdaLNStep.table_identity
    assert identity(original, torch.device("cpu")) == identity(tiny_original(transformer_module), torch.device("cpu"))
    assert identity(original, torch.device("cpu"))["weights_fingerprint"] != identity(other, torch.device("cpu"))[
        "weights_fingerprint"]


def test_streaming_reader_matches_the_original_class_and_hands_out_one_block_at_a_time(transformer_module, checkpoint):
    import torch

    original, folder = checkpoint
    reader = transformer_module.MiniMaxH3AdaLNCheckpointReader.from_pretrained(folder, subfolder=None)
    seen = []
    for weight, bias in reader.iter_block_projections():
        seen.append((weight.shape, bias.shape))
    assert len(seen) == 3
    timestep = torch.tensor([0.25, 0.75])
    model = transformer_module.MiniMaxH3SplitAdaLNTransformer3DModel.from_pretrained(folder).eval()
    model.precompute_adaln_modulation([timestep], "cpu", projections=reader)
    original.precompute_adaln_modulation([timestep], "cpu")
    key = model._adaln_cache_key(timestep)
    assert all(torch.equal(a, b) for block_a, block_b in zip(model._adaln_modulation_cache[key],
                                                              original._adaln_modulation_cache[key])
               for a, b in zip(block_a, block_b))
    original.clear_adaln_modulation()


def test_prompt_embeds_capture_only_the_read_layer_bitwise(transformer_module):
    """get_qwen3vl_prompt_embeds keeps one hidden state through a hook instead of output_hidden_states=True."""
    import torch

    encoders = importlib.import_module("diffusers_modules.local.encoders")
    conditioner = tiny_conditioner()
    token_ids = [3, 17, 42, 5, 99, 7, 11]

    class Processor:
        @staticmethod
        def create_mm_token_type_ids(batch):
            return [[0] * len(ids) for ids in batch]

    layer = conditioner.model.language_model.layers[2]
    with torch.no_grad():
        expected = conditioner.model(**encoder_inputs()).hidden_states[3]
        hooks = dict(layer._forward_hooks)
        embeds = encoders.get_qwen3vl_prompt_embeds(conditioner, Processor(), token_ids, text_encoder_layer=3,
                                                    device=torch.device("cpu"), dtype=torch.float32)
    assert torch.equal(embeds, expected)
    assert dict(layer._forward_hooks) == hooks  # the capture hook is removed after the call
