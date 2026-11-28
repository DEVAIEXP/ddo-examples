"""MiniMax-H3 frame-batched pixel denormalization is bitwise identical to the whole-clip pass (CPU only).

Refs huggingface/diffusers#15119. On a CPU-only test the device and the host coincide, so this checks the values,
dtype, shape and output placement contract; the device-memory effect is measured in the GPU runs.
"""

import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "modular_diffusers" / "custom_blocks" / "minimax_h3"

pytestmark = pytest.mark.skipif(not (BLOCKS / "modular_config.json").is_file(),
                                reason="the ignored minimax_h3 custom-block clone is not present")

PIXEL_MEAN = [0.485, 0.456, 0.406]
PIXEL_STD = [0.229, 0.224, 0.225]


@pytest.fixture
def decoders(monkeypatch):
    import torch
    from diffusers import ModularPipelineBlocks

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("CPU tests must not initialize CUDA"))
    ModularPipelineBlocks.from_pretrained(str(BLOCKS), trust_remote_code=True)
    return importlib.import_module("diffusers_modules.local.decoders")


def whole_clip(video):
    """The unmodified Diffusers 0.43.0 expression."""
    import torch

    pixel_mean = torch.tensor(PIXEL_MEAN).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(PIXEL_STD).view(1, -1, 1, 1, 1)
    return (video.float() * pixel_std + pixel_mean).clamp(0, 1)


@pytest.mark.parametrize("num_frames,frames_per_batch", [(1, 8), (7, 8), (8, 8), (21, 8), (124, 8), (17, 5)])
def test_frame_batches_match_the_whole_clip_bitwise(decoders, num_frames, frames_per_batch):
    import torch

    torch.manual_seed(num_frames)
    # Out-of-range values exercise the clamp on both sides; bfloat16 is the decoder's output dtype.
    video = (torch.randn(1, 3, num_frames, 6, 10) * 3).to(torch.bfloat16)
    expected = whole_clip(video)
    observed = decoders._denormalize_video(
        video, PIXEL_MEAN, PIXEL_STD, device=torch.device("cpu"), output_device=torch.device("cpu"),
        frames_per_batch=frames_per_batch)
    assert observed.dtype == torch.float32 and observed.shape == expected.shape
    assert torch.equal(observed, expected)


def test_postprocessed_outputs_are_unchanged(decoders):
    import numpy as np
    import torch
    from diffusers.video_processor import VideoProcessor

    processor = VideoProcessor(vae_scale_factor=16, do_normalize=False)
    video = (torch.randn(1, 3, 13, 6, 10) * 3).to(torch.bfloat16)
    expected = whole_clip(video)
    observed = decoders._denormalize_video(
        video, PIXEL_MEAN, PIXEL_STD, device=torch.device("cpu"), output_device=torch.device("cpu"))
    assert np.array_equal(processor.postprocess_video(observed, output_type="np"),
                          processor.postprocess_video(expected, output_type="np"))
    assert torch.equal(processor.postprocess_video(observed, output_type="pt"),
                       processor.postprocess_video(expected, output_type="pt"))
    pil_observed = processor.postprocess_video(observed, output_type="pil")[0]
    pil_expected = processor.postprocess_video(expected, output_type="pil")[0]
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(pil_observed, pil_expected))


def test_decode_step_input_is_opt_in(decoders):
    import inspect

    step = decoders.MiniMaxH3VideoDecodeStep()
    (param,) = [p for p in step.inputs if p.name == "denormalize_frames"]
    assert param.default is None and param.type_hint is int
    source = inspect.getsource(decoders.MiniMaxH3VideoDecodeStep.__call__)
    # `None` keeps the original whole-clip expression; a value routes through the frame batches.
    assert "if block_state.denormalize_frames is None:" in source
    assert "video = (video.float() * pixel_std + pixel_mean).clamp(0, 1)" in source
    assert 'output_device=device if block_state.output_type == "pt" else torch.device("cpu")' in source
