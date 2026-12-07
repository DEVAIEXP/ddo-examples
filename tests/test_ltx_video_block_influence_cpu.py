"""LTX-2.3 video block-influence probe on a tiny two-stream stand-in (CPU only)."""

import pytest
import torch

from scripts.helpers.ltx2.block_influence import LTXBlockInfluenceProbe


class Block(torch.nn.Module):
    """Two residual streams like an LTX-2.3 block; `inplace` mimics --inplace-residuals."""

    def __init__(self, scale, inplace=False):
        super().__init__()
        self.scale, self.inplace = scale, inplace

    def forward(self, hidden_states, audio_hidden_states, temb=None):
        if self.inplace:
            hidden_states.add_(self.scale * temb)
            return hidden_states, audio_hidden_states
        return hidden_states + self.scale * temb, audio_hidden_states * (1 + self.scale)


class Transformer(torch.nn.Module):
    def __init__(self, scales, inplace=False):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList(Block(scale, inplace) for scale in scales)

    def forward(self, video, audio, step):
        temb = torch.full_like(video, float(step + 1))
        for block in self.transformer_blocks:
            video, audio = block(hidden_states=video, audio_hidden_states=audio, temb=temb)
        return video, audio


def inputs():
    generator = torch.Generator().manual_seed(0)
    return torch.randn(1, 40, 8, generator=generator), torch.randn(1, 6, 4, generator=generator)


def test_probe_ranks_blocks_per_stream_and_leaves_outputs_unchanged():
    model = Transformer([0.5, 0.01, 0.1])
    video, audio = inputs()
    with torch.inference_mode():  # the runner's denoise mode: tensors carry no version counter
        expected = [model(video, audio, step) for step in range(3)]
        probe = LTXBlockInfluenceProbe(video_sample_rows=16).attach(model)
        actual = [model(video, audio, step) for step in range(3)]
    for (a_video, a_audio), (e_video, e_audio) in zip(actual, expected):
        assert torch.equal(a_video, e_video) and torch.equal(a_audio, e_audio)
    report = probe.report()
    probe.detach()
    assert report["schema"] == "ltx2_video_block_influence_v1" and len(report["forwards"]) == 3
    assert report["rows"] == {"video": 40, "audio": 6}
    first = report["forwards"][0]["video"]
    assert first["step_relative_change"] == [None, None, None]
    assert all(value is not None for value in report["forwards"][1]["audio"]["step_relative_change"])
    assert report["summary"]["video"]["lowest_update_blocks"][0] == 1
    assert report["summary"]["audio"]["lowest_update_blocks"][0] == 1
    assert len(report["summary"]["video"]["lowest_step_change_blocks"]) == 3
    assert not probe._handles


def test_probe_refuses_in_place_blocks():
    model = Transformer([0.5], inplace=True)
    LTXBlockInfluenceProbe().attach(model)
    video, audio = inputs()
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inplace-residuals"):
        model(video, audio, 0)
    model.transformer_blocks[0].inplace_residuals = True  # the LTX block flag
    with pytest.raises(RuntimeError, match="inplace-residuals"):
        LTXBlockInfluenceProbe().attach(model)


@pytest.mark.parametrize("refused", ["--inplace-residuals", "--build-ddo-profile"])
def test_diagnostic_entry_refuses_controls_the_probe_cannot_measure(refused):
    from scripts.ltx2_video.diagnose_block_influence import split_arguments

    probe_args, runner_args = split_arguments(["--probe-video-sample-rows", "64", "--steps", "8"])
    assert probe_args.probe_video_sample_rows == 64 and runner_args == ["--steps", "8"]
    with pytest.raises(SystemExit):
        split_arguments(["--steps", "8", refused])
