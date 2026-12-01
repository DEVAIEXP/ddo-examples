"""CPU-only reporting/lifecycle contracts; no model download or CUDA execution."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.helpers import inference_utils
from scripts.helpers.runner_reporting import RunnerReporting, add_reporting_arguments


class Tracker:
    def __init__(self, device, metrics, **kwargs):
        self.metrics = metrics
        self.global_peak_vram = 1
        self.global_peak_vram_absolute = 2
        self.global_peak_ram = 3
        self.monitor = SimpleNamespace(ram_metric=kwargs["memory_monitor"])
        self.fail_stop = False
        self.ended = []
        self.reports = []

    def step_start(self, name):
        return 0

    def step_end(self, name, start):
        self.ended.append(name)
        if self.fail_stop:
            raise RuntimeError("monitor failure")

    def record_ddo_metrics(self, report, component):
        self.reports.append(component)


def arguments(tmp_path):
    parser = add_reporting_arguments(argparse.ArgumentParser())
    args = parser.parse_args([])
    args.output_dir = tmp_path
    args.show_metrics = False
    return args


@pytest.mark.parametrize("available", [True, False])
def test_driver_report_precedes_tracker_clock(monkeypatch, capsys, available):
    clock = [1]

    def query(*args, **kwargs):
        clock[0] += 3
        if not available:
            raise FileNotFoundError("nvidia-smi")
        return SimpleNamespace(stdout="0, 617.42\n1, [N/A]\n")

    monkeypatch.setattr(inference_utils.subprocess, "run", query)
    monkeypatch.setattr(inference_utils, "time", SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr(inference_utils.torch.cuda, "init", lambda: None)
    monkeypatch.setattr(inference_utils, "get_gpu_used_gb", lambda device: 0)
    metrics = {}
    tracker = inference_utils.RunTracker("cuda:0", metrics, show_metrics=False)
    clock[0] += 2

    assert tracker.total_elapsed() == 2
    assert metrics["nvidia_driver_versions"] == (
        [{"nvidia_smi_index": "0", "driver_version": "617.42"}] if available else None
    )
    assert ("GPU 0 617.42" if available else "unavailable") in capsys.readouterr().out


@pytest.mark.parametrize("stdout, link, printed", [
    ("0, 617.42, 16, 16, 4\n", {"width": 16, "width_max": 16, "gen_max": 4, "reduced_width": False},
     "GPU 0 617.42, PCIe x16"),
    ("0, 617.42, 8, 16, 4\n", {"width": 8, "width_max": 16, "gen_max": 4, "reduced_width": True},
     "GPU 0 617.42, PCIe x8 (REDUCED, max x16"),
    ("0, 617.42, [N/A], [N/A], [N/A]\n", None, "GPU 0 617.42\n"),
])
def test_driver_report_shows_the_pcie_link_width(monkeypatch, capsys, stdout, link, printed):
    calls = []

    def query(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=stdout)

    monkeypatch.setattr(inference_utils.subprocess, "run", query)
    metrics = {}
    inference_utils.record_nvidia_driver(metrics)
    assert len(calls) == 1  # driver and link share one nvidia-smi query
    assert metrics["nvidia_driver_versions"] == [{"nvidia_smi_index": "0", "driver_version": "617.42"}]
    expected = None if link is None else [{"nvidia_smi_index": "0", **link, "observation": "run_start"}]
    assert metrics["nvidia_pcie_links"] == expected
    assert printed in capsys.readouterr().out


def test_reporting_defaults_are_opt_in_for_cuda_and_purge(tmp_path):
    args = arguments(tmp_path)
    assert args.memory_monitor == "rss"
    assert args.metrics_level == 2
    assert not args.ddo_gpu_timing
    assert not args.purge_before_transformer


def test_success_and_partial_error_reports_use_same_schema(tmp_path):
    args = arguments(tmp_path)
    metrics = {"events": [], "steps": []}
    with RunnerReporting(args, metrics, "cpu", tracker_factory=Tracker) as session, session.phase("prepare"):
        metrics["prepared"] = True
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["status"] == "completed"
    assert saved["reporting_schema_version"] == 2
    assert saved["requested_controls"]["memory_monitor"] == "rss"
    assert saved["global_peak_ram_gb"] == 3
    assert not (tmp_path / "metrics.json.tmp").exists()

    error = RuntimeError("original forward failure")
    with (
        pytest.raises(RuntimeError) as caught,
        RunnerReporting(args, metrics, "cpu", tracker_factory=Tracker) as session,
        session.phase("denoise"),
    ):
        raise error
    assert caught.value is error
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["status"] == "failed"
    assert saved["failed_phase"] == "denoise"
    assert saved["prepared"] is True


def test_monitor_failure_does_not_mask_original_failure(tmp_path):
    error = ValueError("model failure")
    with (
        pytest.raises(ValueError) as caught,
        RunnerReporting(arguments(tmp_path), {"events": [], "steps": []}, "cpu", tracker_factory=Tracker) as session,
    ):
        session.tracker.fail_stop = True
        with session.phase("denoise"):
            raise error
    assert caught.value is error
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["cleanup_errors"] == ["monitor failure"]
    assert saved["error_notes"]


def test_interruption_stops_phase_and_saves_report(tmp_path):
    with (
        pytest.raises(KeyboardInterrupt),
        RunnerReporting(arguments(tmp_path), {"events": [], "steps": []}, "cpu", tracker_factory=Tracker) as session,
        session.phase("denoise"),
    ):
        raise KeyboardInterrupt()
    assert session.tracker.ended == ["denoise"]
    assert json.loads((tmp_path / "metrics.json").read_text())["status"] == "interrupted"


def test_disabled_metrics_do_not_write_files(tmp_path):
    args = arguments(tmp_path)
    args.save_metrics = False
    with RunnerReporting(args, {"events": [], "steps": []}, "cpu", tracker_factory=Tracker):
        pass
    assert not (tmp_path / "metrics.json").exists()


def test_public_report_consumption_respects_detail_level(tmp_path):
    args = arguments(tmp_path)
    with RunnerReporting(args, {"events": [], "steps": []}, "cpu", tracker_factory=Tracker) as session:
        session.report(object(), "transformer")
        args.metrics_level = 1
        session.report(object(), "text_encoder")
    assert session.tracker.reports == ["transformer"]
