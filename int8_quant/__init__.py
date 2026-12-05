"""INT8 W8A8 linears for Diffusers models (provisional local module, model-agnostic).

Three pieces, none of which needs a change in the model code:

* `Int8Linear`: an inference linear with an INT8 weight and a float32 scale per output channel, optionally rotated
  by a group-wise Hadamard matrix (ConvRot). Activations are quantized per row on the fly. The kernel backend is
  comfy-kitchen (Apache-2.0, optional dependency) for now; an own backend can replace it behind the same layer.
* `convert_checkpoint`: converts a sharded safetensors checkpoint folder locally. Linears whose weight name matches
  one of the `targets` patterns become `<name>.weight` (INT8) and `<name>.weight_scale` (float32 `[out, 1]`);
  tensors matching `exclude` are dropped; everything else is copied. The scheme is recorded in
  `int8_quantization.json` and in each shard's metadata (`ddo_int8`). Parameter names never change.
* `int8_model_class`: a subclass of any Diffusers model class whose `from_config` replaces the matching `nn.Linear`
  modules with `Int8Linear` right after construction, before `from_pretrained` loads the weights, so the converted
  checkpoint loads through the normal loader (and through DDO's weight-aware loader). The model class itself is not
  modified, like ComfyUI's operation injection keeps its model code free of quantization formats.

Read compatibility with ComfyUI `int8_tensorwise` checkpoints: they use the same per-layer names
(`<name>.weight` INT8, `<name>.weight_scale`) plus `<name>.comfy_quant` JSON entries, which the loading class
ignores; the caller must make sure those entries describe the same rotation group and per-channel scales.

The output approximates the original model and must be judged on the generated media.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from collections.abc import Iterable, Sequence
from importlib import metadata as package_metadata
from pathlib import Path

import torch
import torch.nn as nn

FORMAT = "ddo_int8_w8a8_v1"
CONVERSION_FILE = "int8_quantization.json"
SHARD_METADATA_KEY = "ddo_int8"
COMFYUI_QUANT_SUFFIX = r"\.comfy_quant$"


class Int8Linear(nn.Module):
    """W8A8 inference linear: INT8 weight (rotated when ConvRot is used) and float32 scales.

    `group_size=0`: one scale per output channel (`weight_scale [out, 1]`), activations quantized per row; runs on
    comfy-kitchen's `int8_linear`. `group_size=128`: one scale per output channel and 128 input columns
    (`weight_scale [out, in / 128]`), activations quantized per 128 columns after the group-256 regular Hadamard
    rotation; runs on the own Triton kernels in `int8_quant.triton_g128` (scales applied inside the K loop)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, convrot_groupsize: int | None = 256,
                 bias_dtype: torch.dtype | None = None, group_size: int = 0):
        super().__init__()
        if group_size not in (0, 128):
            raise ValueError("group_size must be 0 (per channel) or 128")
        if group_size and (convrot_groupsize != 256 or in_features % 256):
            raise ValueError("Group-128 INT8 linears use group-256 ConvRot on an input size divisible by 256")
        self.in_features = in_features
        self.out_features = out_features
        self.convrot_groupsize = convrot_groupsize
        self.group_size = group_size
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.int8), requires_grad=False)
        scale_columns = in_features // group_size if group_size else 1
        self.weight_scale = nn.Parameter(torch.empty(out_features, scale_columns, dtype=torch.float32),
                                         requires_grad=False)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=bias_dtype), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.group_size:
            from .triton_g128 import int8_linear_g128

            return int8_linear_g128(hidden_states, self.weight, self.weight_scale, self.bias)
        try:
            from comfy_kitchen import int8_linear
        except ImportError as error:
            raise ImportError("Int8Linear needs the optional comfy-kitchen package.") from error
        bias = None if self.bias is None else self.bias.to(hidden_states.dtype)
        return int8_linear(hidden_states, self.weight, self.weight_scale, bias=bias, out_dtype=hidden_states.dtype,
                           convrot=bool(self.convrot_groupsize), convrot_groupsize=self.convrot_groupsize or 256)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, "
                f"convrot={self.convrot_groupsize}, group_size={self.group_size}")


def _compiled(patterns: Iterable[str]) -> list[re.Pattern]:
    compiled = [re.compile(pattern) for pattern in patterns]
    if not compiled:
        raise ValueError("At least one target pattern is required")
    return compiled


def replace_linears(model: nn.Module, targets: Sequence[str], convrot_groupsize: int | None = 256,
                    group_size: int = 0) -> list[str]:
    """Replace every `nn.Linear` whose module name fully matches a target pattern with an `Int8Linear`."""
    patterns = _compiled(targets)
    replaced = []
    for name, module in list(model.named_modules()):
        if type(module) is nn.Linear and any(pattern.fullmatch(name) for pattern in patterns):
            parent_name, _, attribute = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            bias = module.bias is not None
            setattr(parent, attribute, Int8Linear(module.in_features, module.out_features, bias=bias,
                                                  convrot_groupsize=convrot_groupsize,
                                                  bias_dtype=module.bias.dtype if bias else None,
                                                  group_size=group_size))
            replaced.append(name)
    if not replaced:
        raise ValueError("No nn.Linear module matched the INT8 target patterns")
    return replaced


def int8_model_class(base_cls: type, targets: Sequence[str], convrot_groupsize: int | None = 256,
                     group_size: int = 0) -> type:
    """A subclass of the Diffusers model class `base_cls` that builds the matching linears as `Int8Linear`.

    Only `from_config` is overridden: Diffusers' `from_pretrained` constructs the model through it and loads the
    weights afterwards. Float32 scales are kept in float32 and ComfyUI `comfy_quant` entries are ignored on load.
    """
    targets = tuple(targets)
    _compiled(targets)

    def from_config(cls, config=None, return_unused_kwargs=False, **kwargs):
        result = super(subclass, cls).from_config(config, return_unused_kwargs=return_unused_kwargs, **kwargs)
        model = result[0] if isinstance(result, tuple) else result
        model._int8_replaced_linears = replace_linears(model, targets, convrot_groupsize, group_size)
        return result

    keep = list(getattr(base_cls, "_keep_in_fp32_modules", None) or [])
    ignore = list(getattr(base_cls, "_keys_to_ignore_on_load_unexpected", None) or [])
    subclass = type(f"Int8{base_cls.__name__}", (base_cls,), {
        "from_config": classmethod(from_config),
        "_keep_in_fp32_modules": keep + ["weight_scale"],
        "_keys_to_ignore_on_load_unexpected": ignore + [COMFYUI_QUANT_SUFFIX],
        "_int8_targets": targets,
        "_int8_convrot_groupsize": convrot_groupsize,
        "__module__": base_cls.__module__,
    })
    return subclass


def read_conversion(folder: str | Path) -> dict:
    """The `int8_quantization.json` of a converted folder, after checking its format."""
    record = json.loads((Path(folder) / CONVERSION_FILE).read_text(encoding="utf-8"))
    if record.get("format") != FORMAT:
        raise ValueError(f"{folder} is not a {FORMAT} checkpoint (format {record.get('format')!r})")
    record.setdefault("group_size", 0)  # records written before group-128 support are per channel
    return record


def convert_checkpoint(source: str | Path, output: str | Path, targets: Sequence[str], *,
                       exclude: Sequence[str] = (), convrot_groupsize: int | None = 256, device: str = "cpu",
                       shard_bytes: int = 5 << 30, notice: str | None = None, provenance: dict | None = None,
                       log=print, group_size: int = 0) -> dict:
    """Convert a sharded safetensors folder (config.json + index + shards) to the INT8 layout; returns the record.

    `targets` and `exclude` are regular expressions matched in full against module names (`targets`, the weight
    name without `.weight`) and tensor names (`exclude`). The weights are rotated and quantized with comfy-kitchen's
    own quantizer, so they match the rotation its `int8_linear` applies to the activations. With `group_size=128`
    they are rotated by the same regular Hadamard matrix and quantized per output channel and 128 input columns by
    `int8_quant.triton_g128.quantize_weight_g128` (PyTorch only), for the Triton group-128 kernels.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    source, output = Path(source), Path(output)
    target_patterns, exclude_patterns = _compiled(targets), [re.compile(p) for p in exclude]
    index = json.loads((source / "diffusion_pytorch_model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output folder {output} is not empty; refusing to overwrite.")
    output.mkdir(parents=True, exist_ok=True)

    if group_size not in (0, 128) or (group_size and convrot_groupsize != 256):
        raise ValueError("group_size must be 0, or 128 with group-256 ConvRot")
    if group_size:
        from .triton_g128 import quantize_weight_g128
    else:
        from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout
    scheme = {"format": FORMAT, "group_size": group_size,
              "weights": "int8_per_128_group_symmetric" if group_size else "int8_per_output_channel_symmetric",
              "activations": "int8_per_128_group_dynamic" if group_size else "int8_per_row_dynamic",
              "backend": "triton_g128" if group_size else "comfy_kitchen", "convrot_groupsize": convrot_groupsize,
              "rotation": "comfy_kitchen_regular_hadamard" if convrot_groupsize else None,
              "targets": list(targets), "exclude": list(exclude)}
    shard_metadata = {"format": "pt", SHARD_METADATA_KEY: json.dumps(scheme, sort_keys=True)}
    started = time.perf_counter()
    counts = {"quantized": 0, "copied": 0, "excluded": 0}
    pending: dict = {}
    pending_bytes = 0
    written: list[tuple[str, list[str]]] = []

    def write_pending():
        nonlocal pending, pending_bytes
        if pending:
            name = f"part-{len(written) + 1:05d}.safetensors"
            save_file(pending, str(output / name), metadata=shard_metadata)
            written.append((name, list(pending)))
            log(f"wrote {name}: {len(pending)} tensors ({time.perf_counter() - started:.1f} s)")
            pending, pending_bytes = {}, 0

    def add(key, tensor):
        nonlocal pending_bytes
        size = tensor.numel() * tensor.element_size()
        if pending and pending_bytes + size > shard_bytes:
            write_pending()
        pending[key] = tensor
        pending_bytes += size

    files: dict[str, list[str]] = {}
    for key, file_name in weight_map.items():
        files.setdefault(file_name, []).append(key)
    for file_name in sorted(files):
        with safe_open(str(source / file_name), framework="pt", device="cpu") as handle:
            for key in sorted(files[file_name]):
                if any(pattern.fullmatch(key) for pattern in exclude_patterns):
                    counts["excluded"] += 1
                    continue
                tensor = handle.get_tensor(key)
                module = key[: -len(".weight")] if key.endswith(".weight") else None
                if module is not None and tensor.dim() == 2 and any(p.fullmatch(module) for p in target_patterns):
                    if group_size:
                        qdata, scale = quantize_weight_g128(tensor.to(device=device))
                    else:
                        qdata, params = TensorWiseINT8Layout.quantize(
                            tensor.to(device=device, dtype=torch.float32), is_weight=True, per_channel=True,
                            convrot=bool(convrot_groupsize), convrot_groupsize=convrot_groupsize or 256)
                        scale = params.scale.reshape(-1, 1)
                    add(key, qdata.to("cpu").contiguous())
                    add(f"{module}.weight_scale", scale.to("cpu", torch.float32).contiguous())
                    counts["quantized"] += 1
                else:
                    add(key, tensor.contiguous())
                    counts["copied"] += 1
    write_pending()
    if not counts["quantized"]:
        raise ValueError("No weight matched the INT8 target patterns")

    total = len(written)
    new_map = {}
    for position, (name, keys) in enumerate(written, start=1):
        final = f"diffusion_pytorch_model-{position:05d}-of-{total:05d}.safetensors"
        (output / name).rename(output / final)
        new_map.update({key: final for key in keys})
    total_size = sum((output / name).stat().st_size for name in set(new_map.values()))
    (output / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": dict(sorted(new_map.items()))}, indent=2),
        encoding="utf-8")
    shutil.copyfile(source / "config.json", output / "config.json")
    record = {**scheme, "counts": counts, "total_size_bytes": total_size, "shards": total,
              "source": {"folder": str(source), **(provenance or {})},
              "converter": {"torch": torch.__version__,
                            "comfy_kitchen": None if group_size else package_metadata.version("comfy-kitchen"),
                            "device": device, "seconds": round(time.perf_counter() - started, 1)}}
    (output / CONVERSION_FILE).write_text(json.dumps(record, indent=2), encoding="utf-8")
    if notice:
        (output / "NOTICE.txt").write_text(notice, encoding="utf-8")
    return record
