"""The INT8 precision cases keep the eight-second VMM Fast workload; only the transformer and attention change."""

import argparse
import json

import pytest

from benchmarks import run_benchmark as video


@pytest.fixture
def runtime_args(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setattr(video, 'current_platform', lambda: 'windows')
    monkeypatch.setattr(video.ctypes, 'windll', SimpleNamespace(
        shell32=SimpleNamespace(IsUserAnAdmin=lambda: True)), raising=False)
    return argparse.Namespace(platform='windows', recipe=video.PRESSURE_RECIPE, family='runtime', case='vmm-fast',
                              checkpoint=tmp_path, custom_blocks=tmp_path, fixtures_dir=tmp_path,
                              profile_file=None, expandable_segments=False, vram_gib=8,
                              int8_checkpoint=tmp_path / 'int8')


@pytest.mark.parametrize('name', list(video.INT8_CASES))
def test_int8_case_is_the_measured_vmm_fast_command_without_profile(runtime_args, name):
    base = video.video_runtime_plan(runtime_args)['cases']['vmm-fast']
    runtime_args.family, runtime_args.case = 'precision', name
    plan = video.video_int8_plan(runtime_args)
    case = plan['cases'][name]
    assert plan['family'] == 'precision' and case['routes'] == base['routes'] and case['profile'] is None
    assert [stage['name'] for stage in case['stages']] == ['measure']
    command = case['stages'][0]['command']
    root = str(runtime_args.int8_checkpoint.resolve())
    assert command[-2:] == ['--int8-transformer', root] and case['int8_checkpoint'] == root
    expected = base['stages'][-1]['command'].copy()
    position = expected.index('--ddo-profile')
    del expected[position:position + 2]
    expected[expected.index('--video-self-attention') + 1] = video.INT8_CASES[name]
    assert command[:-2] == expected
    assert case['stages'][0]['environment'] == base['stages'][-1]['environment']
    if video.INT8_CASES[name] == 'default':
        assert 'attention_operator' not in case
    else:
        assert case['attention_operator'] == video.VIDEO_ATTENTION_CASES[video.INT8_CASES[name]][1]


def converted(tmp_path, **changes):
    folder = tmp_path / 'transformer'
    folder.mkdir()
    record = {'format': 'ddo_int8_w8a8_v1', 'group_size': 128, 'convrot_groupsize': 256, 'backend': 'triton_g128',
              'counts': {'quantized': 1344}, 'source': {'model': 'OzzyGT/LTX-2.3-Distilled-1.1'}, **changes}
    (folder / 'int8_quantization.json').write_text(json.dumps(record))
    (folder / 'config.json').write_text('{}')
    (folder / 'diffusion_pytorch_model.safetensors.index.json').write_text(
        json.dumps({'weight_map': {'weight': 'shard.safetensors'}}))
    (folder / 'shard.safetensors').write_bytes(b'CPU fixture payload')
    return folder


def test_int8_identity_hashes_payload_and_kernel_sources(tmp_path):
    folder = converted(tmp_path)
    original = video.video_int8_identity(tmp_path)
    assert len(original['files']) == 4 and set(original['kernel_sha256']) == set(video.INT8_KERNEL_SOURCES)
    assert original['conversion']['group_size'] == 128 and original['triton_version']
    (folder / 'shard.safetensors').write_bytes(b'Changed fixture payload')
    assert video.video_int8_identity(tmp_path)['files'] != original['files']


@pytest.mark.parametrize('changes', [{'group_size': 0}, {'backend': 'comfy_kitchen'}, {'format': 'other'}])
def test_int8_identity_rejects_other_schemes(tmp_path, changes):
    converted(tmp_path, **changes)
    with pytest.raises(ValueError):
        video.video_int8_identity(tmp_path)


def test_int8_vmm_check_refuses_a_profile_or_the_fp8_route():
    plan = {'platform': 'windows', 'expected_frames': 193}
    case = {'routes': {'transformer': 'vmm_fast_runtime'}, 'preset': 'vmm_fast', 'profile': None,
            'int8_checkpoint': 'ROOT'}
    configuration = {'dynamic_offload_execution_mode': 'vmm_fast_runtime',
                     'dynamic_offload_effective_preset': 'vmm_fast',
                     'dynamic_offload_vmm_source_cache_gb': 24.625, 'dynamic_offload_vmm_source_registered_gb': 24.625,
                     'dynamic_offload_vmm_source_dispatcher': True,
                     'dynamic_offload_vmm_execution_backing_reclaim': False}
    report = {'runner': 'run_dynamic_modular_vmm_distilled', 'dtype': 'torch.bfloat16',
              'transformer_weight_format_requested': 'int8_w8a8_g128', 'num_frames': 193,
              'text_encoder_route_requested': 'native',
              'requested_controls': {'ddo_vmm_total_staging_gb': 1.5, 'text_encoder_native_vmm': True},
              'dynamic_offload_reports': {'transformer': {
                  'configuration': configuration,
                  'runtime': {'vmm': {'fast_source_cache_source_dispatcher_enabled': 1}}}}}
    purges = ['purge_windows_standby_before_transformer']
    video.verify_video_vmm(plan, case, 'measure', report, purges)
    with pytest.raises(ValueError):
        video.verify_video_vmm(plan, case, 'measure', {**report, 'ddo_profile': {'status': 'applied'}}, purges)
    with pytest.raises(ValueError):
        video.verify_video_vmm(plan, case, 'measure',
                               {**report, 'transformer_weight_format_requested': 'bf16'}, purges)


def test_int8_hub_checkpoint_stays_portable_until_the_plan_is_resolved(runtime_args, tmp_path, monkeypatch):
    import scripts.helpers.model_sources as sources

    runtime_args.family, runtime_args.case = 'precision', 'int8-g128'
    runtime_args.int8_checkpoint = video.Path(sources.LTX_VIDEO_INT8)
    plan = video.video_int8_plan(runtime_args)
    case = plan['cases']['int8-g128']
    assert case['int8_checkpoint'] == sources.LTX_VIDEO_INT8
    assert case['stages'][0]['command'][-1] == sources.LTX_VIDEO_INT8
    monkeypatch.setattr(sources, 'resolve_model_source', lambda source, **kwargs: tmp_path / 'snapshot')
    sources.resolve_plan_sources(plan)
    local = str(tmp_path / 'snapshot')
    assert case['int8_checkpoint'] == local and case['stages'][0]['command'][-1] == local
    assert plan['hub_model_sources'] == {sources.LTX_VIDEO_INT8: local}
