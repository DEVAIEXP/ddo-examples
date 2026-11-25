"""CPU contracts for assembling a BF16 Diffusers pipeline folder."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts.helpers.convert_pipeline_bf16 import convert_pipeline


def pipeline_folder(tmp_path):
    source = tmp_path / "snapshot"
    for name, weights in (("text_encoder", "model.safetensors"), ("unet", "diffusion_pytorch_model.safetensors")):
        (source / name).mkdir(parents=True)
        (source / name / "config.json").write_text('{"hidden": 2}\n')
        save_file({"weight": torch.randn(2, 3), "ids": torch.arange(3)}, source / name / weights)
    # Variant files of the same weights sit next to the dense file in Hub snapshots.
    save_file({"weight": torch.randn(2, 3).half()}, source / "text_encoder" / "model.fp16.safetensors")
    (source / "tokenizer").mkdir()
    (source / "tokenizer" / "vocab.json").write_text("{}\n")
    (source / "model_index.json").write_text('{"_class_name": "X"}\n')
    (source / "LICENSE.md").write_text("license\n")
    return source


def test_pipeline_folder_converts_components_and_copies_files(tmp_path):
    source = pipeline_folder(tmp_path)
    output = tmp_path / "bf16"
    report = convert_pipeline(source, output, components=("text_encoder", "unet"),
                              copies=("model_index.json", "tokenizer", "LICENSE.md"),
                              source_repository="org/model", source_revision="abc")
    for name, weights in (("text_encoder", "model.safetensors"), ("unet", "diffusion_pytorch_model.safetensors")):
        saved, original = load_file(output / name / weights), load_file(source / name / weights)
        assert torch.equal(saved["weight"], original["weight"].to(torch.bfloat16))
        assert torch.equal(saved["ids"], original["ids"])
        assert report["components"][name]["weights_name"] == weights
    assert not (output / "text_encoder" / "model.fp16.safetensors").exists()
    for name in ("model_index.json", "tokenizer/vocab.json", "LICENSE.md"):
        assert (output / name).read_bytes() == (source / name).read_bytes()
        assert name in report["copied_files_sha256"]
    assert json.loads((output / "conversion.json").read_text()) == report
    assert (report["source_repository"], report["source_revision"]) == ("org/model", "abc")
    assert not report["cuda_initialized"]


def test_pipeline_refuses_existing_destination_and_missing_entries(tmp_path):
    source = pipeline_folder(tmp_path)
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        convert_pipeline(source, existing, components=("unet",), copies=())
    with pytest.raises(ValueError, match="Missing"):
        convert_pipeline(source, tmp_path / "out", components=("vae",), copies=())
    assert not (tmp_path / "out").exists()
