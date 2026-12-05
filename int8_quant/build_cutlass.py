"""Explicit offline build of the experimental SM86 extension; never called by inference."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutlass-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.cutlass_root.resolve(strict=True)
    source = Path(__file__).resolve().parent / "csrc" / "cutlass_g128.cu"
    if not (root / "include/cute/tensor.hpp").is_file() or not (root / "LICENSE.txt").is_file():
        parser.error("Expected an official CUTLASS checkout with headers and LICENSE.txt")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"
    os.environ["MAX_JOBS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    from setuptools import Distribution
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    if torch.cuda.is_initialized():
        raise RuntimeError("Offline build must not initialize CUDA")
    extension = CUDAExtension("ddo_int8_cutlass_g128", [str(source)],
        include_dirs=[str(root / "include")],
        extra_compile_args={"cxx": [], "nvcc": ["-O3", "--fmad=false", "--expt-relaxed-constexpr",
            *(["-Xcompiler=/Zc:preprocessor", "-Xcompiler=/Zc:__cplusplus"] if os.name == "nt" else [])]})
    distribution = Distribution({"name": "ddo-int8-cutlass-g128", "ext_modules": [extension]})
    command = BuildExtension(distribution, use_ninja=False)
    command.build_lib = str(output)
    command.build_temp = str(output / "objects")
    command.ensure_finalized()
    command.run()
    if torch.cuda.is_initialized():
        raise RuntimeError("Build unexpectedly initialized CUDA")
    artifacts = [p for p in output.iterdir() if p.suffix in (".pyd", ".so")]
    if len(artifacts) != 1:
        raise RuntimeError("Expected exactly one extension artifact")
    shutil.copyfile(root / "LICENSE.txt", output / "CUTLASS-LICENSE.txt")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    record = {"schema": 1, "cuda_initialized": False, "torch": torch.__version__,
              "cuda_build": torch.version.cuda, "architecture": "sm86", "fmad": False,
              "source_sha256": digest(source), "library": str(artifacts[0]),
              "library_sha256": digest(artifacts[0]),
              "cutlass_revision": subprocess.check_output(
                  ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root),
                   "rev-parse", "HEAD"], text=True).strip()}
    (output / "build.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
