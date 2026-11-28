"""Local MiniMax-H3 custom blocks load like the official Diffusers blocks and keep their local classes (CPU only)."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "modular_diffusers" / "custom_blocks" / "minimax_h3"
LOCAL_CLASSES = {
    "transformer": "transformer_minimax_h3", "transformer_ref": "transformer_minimax_h3",
    "vae": "autoencoder_kl_minimax_h3", "audio_vae": "autoencoder_kl_minimax_h3_audio",
    "scheduler": "scheduling_minimax_h3", "audio_scheduler": "scheduling_minimax_h3",
}

pytestmark = pytest.mark.skipif(not (BLOCKS / "modular_config.json").is_file(),
                                reason="the ignored minimax_h3 custom-block clone is not present")


@pytest.fixture
def blocks(monkeypatch):
    import torch
    from diffusers import ModularPipelineBlocks

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("CPU tests must not initialize CUDA"))
    return ModularPipelineBlocks.from_pretrained(str(BLOCKS), trust_remote_code=True)


def names(params):
    return sorted(param.name for param in params if param.name)


# The only local additions to the official workflows: the AdaLN preparation step (refs huggingface/diffusers#15302)
# before the denoising loop, and its optional inputs. It is a no-op for the original transformer class by default.
ADDED_STEPS = {"denoise.prepare_adaln"}
ADDED_INPUTS = {"precompute_adaln", "adaln_table_path", "adaln_projections", "denormalize_frames"}
ADDED_OUTPUTS = {"adaln_preparation"}


@pytest.mark.parametrize("workflow", ["t2va", "fl2va", "ref2va"])
def test_local_workflows_match_the_official_blocks(blocks, workflow):
    from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3Blocks

    local, official = blocks.get_workflow(workflow), MiniMaxH3Blocks().get_workflow(workflow)
    assert type(blocks).__module__ == "diffusers_modules.local.modular_blocks_minimax_h3"
    local_steps = list(local.sub_blocks)
    assert [step for step in local_steps if step not in ADDED_STEPS] == list(official.sub_blocks)
    assert local_steps.index("denoise.prepare_adaln") == local_steps.index("denoise.denoise") - 1
    assert sorted(c.name for c in local.expected_components) == sorted(c.name for c in official.expected_components)
    assert names(local.inputs) == sorted(set(names(official.inputs)) | ADDED_INPUTS)
    assert names(local.outputs) == sorted(set(names(official.outputs)) | ADDED_OUTPUTS)


def test_t2va_does_not_need_the_reference_partition(blocks):
    components = {c.name for c in blocks.get_workflow("t2va").expected_components}
    assert {"transformer", "text_encoder", "vae", "audio_vae"} <= components
    assert "transformer_ref" not in components


def test_component_specs_use_the_local_model_classes(blocks):
    specs = {c.name: c.type_hint for c in blocks.get_workflow("t2va").expected_components}
    for name in ("transformer", "vae", "audio_vae", "scheduler", "audio_scheduler"):
        assert specs[name].__module__ == f"diffusers_modules.local.{LOCAL_CLASSES[name]}"


def test_local_index_points_model_classes_at_local_files_and_official_weights():
    index = json.loads((BLOCKS / "modular_model_index.json").read_text(encoding="utf-8"))
    assert index["_blocks_class_name"] == "MiniMaxH3Blocks"
    for name, module in LOCAL_CLASSES.items():
        library, cls, spec = index[name]
        assert library == f"diffusers_modules.local.{module}" and spec["type_hint"] == [library, cls]
        assert spec["pretrained_model_name_or_path"] == "MiniMaxAI/MiniMax-H3" and spec["subfolder"] == name
    config = json.loads((BLOCKS / "modular_config.json").read_text(encoding="utf-8"))
    assert config["auto_map"]["ModularPipelineBlocks"] == "modular_blocks_minimax_h3.MiniMaxH3Blocks"


def test_entry_module_imports_every_local_module():
    """Local-folder loading copies only the entry module's direct relative imports."""
    import ast

    tree = ast.parse((BLOCKS / "modular_blocks_minimax_h3.py").read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level == 1}
    local = {path.stem for path in BLOCKS.glob("*.py")} - {"__init__", "modular_blocks_minimax_h3"}
    assert local <= imported
