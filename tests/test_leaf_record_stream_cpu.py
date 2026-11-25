"""record_stream is an opt-in of the Leaf controls; the published default stays off."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LTX_IMAGE = ROOT / "scripts/ltx2_image/run_dynamic_modular_distilled.py"


@pytest.fixture(autouse=True)
def forbid_cuda_initialization(monkeypatch):
    import torch

    def refuse_initialization(*args, **kwargs):
        raise AssertionError("CPU tests must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", refuse_initialization)


def parse_ltx_leaf(monkeypatch, *argv):
    from scripts.ltx2_image.run_dynamic_modular_distilled import parse_args

    monkeypatch.setattr(sys, "argv", ["run_diffusers_leaf.py", *argv])
    return parse_args(official_leaf=True)


def test_ltx_image_leaf_keeps_record_stream_off_by_default(monkeypatch):
    assert parse_ltx_leaf(monkeypatch).record_stream is False
    assert parse_ltx_leaf(monkeypatch, "--record-stream").record_stream is True
    with pytest.raises(SystemExit):
        parse_ltx_leaf(monkeypatch, "--record-stream", "--no-stream-offload")


def test_ltx_image_leaf_passes_and_reports_the_choice():
    source = LTX_IMAGE.read_text(encoding="utf-8")
    assert "record_stream=args.record_stream," in source
    assert '"record_stream": args.record_stream}' in source
    assert "record_stream=False," not in source.split("def attach_leaf")[1].split("record_event(")[0]
