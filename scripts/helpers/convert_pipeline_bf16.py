"""Save a Diffusers pipeline folder with its dense components in BF16.

Checkpoint preparation only: no CUDA, no model construction and no forwards.
Each listed component is converted with ``convert_component`` (exact
source-cast equality per tensor); the other listed files and folders, such as
``model_index.json``, tokenizers, scheduler and license, are copied unchanged.
The source is never modified and an existing destination is never
overwritten: the folder is assembled in a staging directory and renamed at the
end. ``conversion.json`` records the source identity and every output hash.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch

from scripts.helpers.convert_safetensors_component_bf16 import convert_component, sha256

DEFAULT_COMPONENTS = ("text_encoder", "text_encoder_2", "unet", "vae")
DEFAULT_COPIES = ("model_index.json", "scheduler", "tokenizer", "tokenizer_2", "LICENSE.md")


def convert_pipeline(source, output, *, components=DEFAULT_COMPONENTS, copies=DEFAULT_COPIES,
                     source_repository=None, source_revision=None):
    source = Path(source).resolve(strict=True)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Destination already exists: {output}")
    if output == source or source in output.parents:
        raise ValueError("Destination must be separate from the source pipeline")
    if not (source / "model_index.json").is_file():
        raise ValueError("Require a Diffusers pipeline folder with model_index.json")
    missing = [name for name in (*components, *copies) if not (source / name).exists()]
    if missing:
        raise ValueError(f"Missing source entries: {', '.join(missing)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ddo-bf16-pipeline-", dir=output.parent) as temporary:
        staging = Path(temporary) / "pipeline"
        staging.mkdir()
        reports = {name: convert_component(source / name, staging / name) for name in components}
        copied = {}
        for name in copies:
            entry = source / name
            if entry.is_dir():
                shutil.copytree(entry, staging / name)
                files = sorted(path for path in (staging / name).rglob("*") if path.is_file())
            else:
                shutil.copy2(entry, staging / name)
                files = [staging / name]
            copied.update({path.relative_to(staging).as_posix(): sha256(path) for path in files})
        report = {
            "schema_version": 1,
            "source_repository": source_repository,
            "source_revision": source_revision,
            "source_directory": str(source),
            "output_dtype": "bfloat16_for_floating_tensors",
            "torch_version": torch.__version__,
            "components": {
                name: {key: value[key] for key in ("weights_name", "source_sha256", "output_sha256",
                                                     "source_dtypes", "tensor_count", "source_cast_equality")}
                for name, value in reports.items()
            },
            "copied_files_sha256": copied,
            "cuda_initialized": torch.cuda.is_initialized(),
        }
        if report["cuda_initialized"]:
            raise RuntimeError("Checkpoint preparation must not initialize CUDA")
        (staging / "conversion.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(f"Destination appeared during conversion: {output}")
        staging.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Diffusers pipeline folder (for example a snapshot).")
    parser.add_argument("--output", type=Path, required=True, help="New output directory; no overwrite.")
    parser.add_argument("--components", nargs="+", default=list(DEFAULT_COMPONENTS))
    parser.add_argument("--copy", dest="copies", nargs="+", default=list(DEFAULT_COPIES))
    parser.add_argument("--source-repository", help="Recorded provenance, for example the Hub repository id.")
    parser.add_argument("--source-revision", help="Recorded provenance, for example the Hub commit.")
    args = parser.parse_args()
    result = convert_pipeline(args.source, args.output, components=args.components, copies=args.copies,
                              source_repository=args.source_repository, source_revision=args.source_revision)
    print(json.dumps(result, indent=2))
