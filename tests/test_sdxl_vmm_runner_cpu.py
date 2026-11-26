"""The SDXL VMM runner stages the official blocks with native whole-component UNet ownership."""

import ast
import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VMM = ROOT / "scripts/sdxl/run_dynamic_modular_vmm.py"
LINEAR = ROOT / "scripts/sdxl/run_dynamic_modular.py"


@pytest.fixture
def runner(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda *a, **k: pytest.fail("CPU tests must not initialize CUDA"))
    # --help keeps the import-time allocator bootstrap from relaunching the test process.
    monkeypatch.setattr(sys, "argv", ["run_dynamic_modular_vmm.py", "--help"])
    sys.modules.pop("scripts.sdxl.run_dynamic_modular_vmm", None)
    return importlib.import_module("scripts.sdxl.run_dynamic_modular_vmm")


def phase_names(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "phase"
             and node.args and isinstance(node.args[0], ast.Constant)]
    return [node.args[0].value for node in sorted(calls, key=lambda node: (node.lineno, node.col_offset))]


def test_vmm_runner_measures_the_same_phases_as_the_linear_runner():
    assert phase_names(VMM) == phase_names(LINEAR)


def test_bootstrap_precedes_cuda_owning_imports():
    source = VMM.read_text(encoding="utf-8")
    bootstrap = source.index("ensure_vmm_fast_process()")
    assert source.index("configure_pytorch_allocator()") < bootstrap
    assert bootstrap < source.index("import torch") and bootstrap < source.index("from diffusers import")


def test_unet_uses_native_component_ownership(runner):
    from diffusers_dynamic_offloader import resolve_dynamic_offload_backend

    args = runner.parse_args([])
    assert (args.ddo_backend, args.ddo_preset, args.dtype, args.model_variant) == ("vmm", "auto", "bfloat16", None)
    route = resolve_dynamic_offload_backend(args.ddo_backend, args.ddo_preset)
    config = runner.unet_vmm_config(route.build_config_from_args(args), "cuda:0")
    assert config.execution_mode == "vmm_fast_runtime" and config.vmm_native_transport
    assert config.vmm_component_tensor_ownership and not config.vmm_execution_auxiliary_ownership
    assert config.vmm_module_pattern == ".*" and str(config.execution_device) == "cuda:0"


def test_profile_names_and_rejected_routes(runner):
    name = runner.parse_args(["--ddo-profile", "auto", "--build-ddo-profile"]).ddo_profile
    assert name.startswith("sdxl-1024x1024-")
    assert runner.parse_args(["--ddo-profile", "auto", "--guidance-scale", "1"]).ddo_profile != name
    for argv in (["--ddo-backend", "linear"], ["--ddo-preset", "nvme_baseline"], ["--build-ddo-profile"],
                 ["--steps", "0"], ["--custom-blocks", "x"]):
        with pytest.raises(SystemExit):
            runner.parse_args(argv)


def test_components_use_the_documented_routes():
    source = VMM.read_text(encoding="utf-8")
    assert "model_loader=UNet2DConditionModel" in source and "apply_dynamic=False" in source
    assert 'inspect_vmm_component(component="unet")' in source
    assert 'route="dynamic_offload"' in source and 'enable_offload(vae, component="vae", route="none"' in source
    assert 'preset="diffusers_leaf_offload_compat"' in source
    assert source.count("pin_execution_device(") == 4
    assert "min(args.steps, VMM_PROFILE_BUILD_STEPS)" in source


def test_text_encoders_default_to_native_and_vae_native_is_opt_in(runner):
    args = runner.parse_args([])
    assert args.text_encoder_native_vmm is True and args.text_encoder_vmm_resident_weight_budget_gb == 4.0
    assert not args.vae_vmm_offload and args.vae_vmm_resident_weight_budget_gb is None
    leaf = runner.parse_args(["--no-text-encoder-native-vmm"])
    assert leaf.text_encoder_native_vmm is False and leaf.text_encoder_vmm_resident_weight_budget_gb is None
    native_vae = runner.parse_args(["--vae-vmm-offload", "--vae-vmm-resident-weight-budget-gb", "0.5"])
    assert native_vae.vae_vmm_offload and native_vae.vae_vmm_resident_weight_budget_gb == 0.5
    for argv in (["--vae-vmm-offload"], ["--vae-vmm-resident-weight-budget-gb", "0.5"],
                 ["--vae-vmm-offload", "--vae-vmm-resident-weight-budget-gb", "0"],
                 ["--vae-vmm-offload", "--vae-vmm-resident-weight-budget-gb", "0.5", "--dtype", "float16"],
                 ["--no-text-encoder-native-vmm", "--text-encoder-vmm-resident-weight-budget-gb", "1"]):
        with pytest.raises(SystemExit):
            runner.parse_args(argv)


def test_native_component_configs_keep_their_own_ceilings(runner):
    from diffusers_dynamic_offloader import resolve_dynamic_offload_backend

    args = runner.parse_args(["--vae-vmm-offload", "--vae-vmm-resident-weight-budget-gb", "0.5"])
    config = runner.unet_vmm_config(resolve_dynamic_offload_backend("vmm", "auto").build_config_from_args(args), "cuda:0")
    encoder = runner.native_text_encoder_config(config, args.text_encoder_vmm_resident_weight_budget_gb)
    vae = runner.native_text_encoder_config(config, args.vae_vmm_resident_weight_budget_gb)
    for component, budget in ((encoder, 4.0), (vae, 0.5)):
        assert component.vmm_component_tensor_ownership and component.vmm_native_transport
        assert component.vmm_resident_weight_budget_gb == budget and component.profile_name is None
