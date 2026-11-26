"""Precomputed MiniMax-H3 AdaLN modulation is exact and leaves the projections unused (CPU only).

Refs huggingface/diffusers#15302: the pruned ComfyUI checkpoints approximate the same modulation with an
interpolated timestep curve; the local transformer instead precomputes it exactly from the original weights.
"""

import importlib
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


def tiny_model(module):
    import torch

    torch.manual_seed(0)
    model = module.MiniMaxH3Transformer3DModel(
        num_attention_heads=2, attention_head_dim=32, hidden_size=64, num_layers=2, num_refiner_layers=1,
        ffn_dim=128, in_channels=4, audio_in_channels=4, text_dim=16, freq_dim=32, time_embed_hidden_dim=32,
        time_embed_dim=16, rope_freq_dim=4,
    ).eval()
    # Random AdaLN projections so the modulation is not trivially zero.
    for block in model.transformer_blocks:
        torch.nn.init.normal_(block.adaln_proj.linear.weight, std=0.2)
        torch.nn.init.normal_(block.adaln_proj.linear.bias, std=0.2)
    return model


def packed_inputs(timestep):
    import torch

    generator = torch.Generator().manual_seed(1)
    text, video, audio = torch.arange(0, 3), torch.arange(3, 7), torch.arange(7, 9)
    token_tags = torch.tensor([1, 1, 1, 0, 0, 0, 0, 2, 2])
    timestep_indices = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 1])
    return dict(
        hidden_states=torch.randn(1, 4, 16, generator=generator),
        audio_hidden_states=torch.randn(1, 2, 4, generator=generator),
        encoder_hidden_states=torch.randn(1, 3, 16, generator=generator),
        timestep=timestep, timestep_indices=timestep_indices, token_tags=token_tags,
        position_ids=torch.randint(0, 8, (9, 3), generator=generator),
        video_indices=video, audio_indices=audio, text_indices=text, return_dict=False,
    )


def test_precomputed_modulation_is_bitwise_identical_and_skips_the_projections(transformer_module):
    import torch

    model = tiny_model(transformer_module)
    timestep = torch.tensor([0.25, 0.75])
    with torch.no_grad():
        video, audio = model(**packed_inputs(timestep))
    assert model.precompute_adaln_modulation([timestep, timestep.clone()], "cpu") == 1
    for block in model.transformer_blocks:
        # Poison the projections: a cached forward must not read them at all.
        block.adaln_proj.linear.weight.data.fill_(float("nan"))
        block.adaln_proj.linear.bias.data.fill_(float("nan"))
    with torch.no_grad():
        cached_video, cached_audio = model(**packed_inputs(timestep))
    assert torch.equal(video, cached_video) and torch.equal(audio, cached_audio)


def test_unknown_timesteps_refuse_instead_of_silently_recomputing(transformer_module):
    import torch

    model = tiny_model(transformer_module)
    model.precompute_adaln_modulation([torch.tensor([0.25, 0.75])], "cpu")
    with pytest.raises(ValueError, match="No precomputed AdaLN modulation"), torch.no_grad():
        model(**packed_inputs(torch.tensor([0.5, 0.75])))
    model.clear_adaln_modulation()
    assert model._adaln_modulation_cache is None
    with torch.no_grad():
        model(**packed_inputs(torch.tensor([0.5, 0.75])))


def test_one_table_per_distinct_timestep_set(transformer_module):
    import torch

    model = tiny_model(transformer_module)
    plan = [torch.tensor([0.25, 0.75]), torch.tensor([0.5, 0.9]), torch.tensor([0.25, 0.75])]
    assert model.precompute_adaln_modulation(plan, "cpu") == 2
    table = model._adaln_modulation_cache[(0.25, 0.75)]
    assert len(table) == len(model.transformer_blocks) and len(table[0]) == 6
    # Two timesteps x three modalities rows of hidden_size values per modulation parameter.
    assert table[0][0].shape == (2 * transformer_module.MINIMAX_H3_MODALITY_NUM, 64)


def test_adapters_on_the_projection_are_refused(transformer_module):
    import torch

    class AdaptedLinear(torch.nn.Linear):
        pass

    model = tiny_model(transformer_module)
    original = model.transformer_blocks[0].adaln_proj.linear
    adapted = AdaptedLinear(original.in_features, original.out_features)
    model.transformer_blocks[0].adaln_proj.linear = adapted
    with pytest.raises(ValueError, match="plain `nn.Linear`"):
        model.precompute_adaln_modulation([torch.tensor([0.25, 0.75])], "cpu")


def test_released_projections_keep_cached_forwards_exact_and_refuse_everything_else(transformer_module):
    import torch

    model = tiny_model(transformer_module)
    timestep = torch.tensor([0.25, 0.75])
    with torch.no_grad():
        expected = model(**packed_inputs(timestep))
    with pytest.raises(ValueError, match="Precompute the AdaLN modulation"):
        model.release_adaln_projections()
    model.precompute_adaln_modulation([timestep], "cpu")
    per_block = sum(p.numel() for p in model.transformer_blocks[0].adaln_proj.parameters())
    assert model.release_adaln_projections() == per_block * len(model.transformer_blocks)
    assert all(block.adaln_proj is None for block in model.transformer_blocks)
    assert not any("adaln_proj" in name for name, _ in model.named_parameters())
    with torch.no_grad():
        assert all(torch.equal(a, b) for a, b in zip(model(**packed_inputs(timestep)), expected))
    with pytest.raises(ValueError, match="released"):
        model.precompute_adaln_modulation([torch.tensor([0.5, 0.9])], "cpu")
    model.clear_adaln_modulation()
    with pytest.raises(ValueError, match="released"), torch.no_grad():
        model(**packed_inputs(timestep))


def test_precompute_refuses_models_that_already_carry_offload_hooks(transformer_module):
    """Hooks that trace execution order would expect the adaln_proj layers a cached forward never runs."""
    import torch
    from diffusers.hooks import HookRegistry, ModelHook

    model = tiny_model(transformer_module)
    # An empty registry (left behind by a pipeline resolving its execution device) is not a hook.
    HookRegistry.check_if_exists_or_initialize(model)
    model.precompute_adaln_modulation([torch.tensor([0.25, 0.75])], "cpu")
    model.clear_adaln_modulation()
    registry = HookRegistry.check_if_exists_or_initialize(model.transformer_blocks[0].adaln_proj.linear)
    registry.register_hook(ModelHook(), "offload")
    with pytest.raises(ValueError, match="before attaching offload hooks"):
        model.precompute_adaln_modulation([torch.tensor([0.25, 0.75])], "cpu")


def test_precompute_leaves_the_time_embedder_in_place(transformer_module):
    import torch

    model = tiny_model(transformer_module)
    before = {name: p.data_ptr() for name, p in model.time_embedder.named_parameters()}
    model.precompute_adaln_modulation([torch.tensor([0.25, 0.75])], "cpu")
    assert {name: p.data_ptr() for name, p in model.time_embedder.named_parameters()} == before


def test_saved_table_reloads_bitwise_and_refuses_any_mismatch(transformer_module, tmp_path):
    import torch

    timestep = torch.tensor([0.25, 0.75])
    identity = {"revision": "abc", "dtype": "float32", "device": "cpu"}
    source = tiny_model(transformer_module)
    with torch.no_grad():
        expected = source(**packed_inputs(timestep))
    source.precompute_adaln_modulation([timestep, torch.tensor([0.5, 0.9])], "cpu")
    path = tmp_path / "adaln.safetensors"
    assert source.save_adaln_modulation(path, identity) > 0

    fresh = tiny_model(transformer_module)
    assert not fresh.load_adaln_modulation(path, {**identity, "revision": "other"}, [timestep], "cpu")
    assert not fresh.load_adaln_modulation(path, identity, [torch.tensor([0.3, 0.75])], "cpu")
    assert fresh._adaln_modulation_cache is None
    assert fresh.load_adaln_modulation(path, identity, [timestep], "cpu")
    fresh.release_adaln_projections()  # the projections were never needed
    with torch.no_grad():
        assert all(torch.equal(a, b) for a, b in zip(fresh(**packed_inputs(timestep)), expected))

    fresh.ADALN_TABLE_FORMAT = 99
    reloaded = tiny_model(transformer_module)
    reloaded.ADALN_TABLE_FORMAT = 99
    assert not reloaded.load_adaln_modulation(path, identity, [timestep], "cpu")
