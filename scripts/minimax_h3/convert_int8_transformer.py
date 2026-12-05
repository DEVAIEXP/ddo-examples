"""Convert the MiniMax-H3 transformer locally to INT8 W8A8 with ConvRot (generic `int8_quant` module).

The six linears of every main transformer block (`to_q`, `to_k`, `to_v`, `to_out.0`, `ff.net.0.proj`, `ff.net.2`)
become INT8 weights rotated by group-256 Hadamard matrices with float32 scales; the AdaLN projections are left out
(inference reads a saved modulation table or the original checkpoint's projections); every other tensor is copied.
The result is `<output>/<subfolder>`, the same layout as the original checkpoint: `transformer` (the `t2va` and
`fl2va` model, loaded by `run_dynamic_modular_vmm.py --int8-transformer <output>`) or `transformer_ref` (the `ref2va`
model, which has its own weights). Both can be converted into the same output folder.

The converted weights are Model Derivatives of MiniMax H3 under the MiniMax H3 Community License Agreement. The output
root receives what its Section III asks of a distribution: a copy of the agreement (`LICENSE-MiniMax-H3`) and a
`NOTICE` with the required notice and a statement of how the files were modified. Distribution is still bound to the
agreement's territorial scope and acceptable-use policy.

    python -B scripts/minimax_h3/convert_int8_transformer.py --group-size 128 --output F:/models/MiniMax-H3-int8-g128
    python -B scripts/minimax_h3/convert_int8_transformer.py --group-size 128 --subfolder transformer_ref \
        --output F:/models/MiniMax-H3-int8-g128
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_PATH = "MiniMaxAI/MiniMax-H3"
# Module names of the quantized linears and tensor names left out, as full-match regular expressions.
INT8_TARGETS = (r"transformer_blocks\.\d+\.attn\.(to_q|to_k|to_v|to_out\.0)",
                r"transformer_blocks\.\d+\.ff\.net\.(0\.proj|2)")
INT8_EXCLUDE = (r"transformer_blocks\.\d+\.adaln_proj\..+",)
CONVROT_GROUPSIZE = 256
SUBFOLDERS = ("transformer", "transformer_ref")
LICENSE_FILE = "LICENSE-MiniMax-H3"
# The notice Section III.4 of the MiniMax H3 Community License Agreement requires, verbatim.
REQUIRED_NOTICE = ("MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. "
                   "All Rights Reserved.")


def notice_text(group_size: int) -> str:
    """The required notice, then the modification statement Section III.2 asks for."""
    scales = ("one float32 scale per output channel and 128 input columns" if group_size
              else "one float32 scale per output channel")
    return (f"{REQUIRED_NOTICE}\n\n"
            f"These weights are Model Derivatives of MiniMax H3 and are distributed under the MiniMax H3 Community "
            f"License Agreement ({LICENSE_FILE}). They were modified from the official MiniMax H3 transformer "
            f"checkpoints (`transformer` and, where present, `transformer_ref`): the attention query, key, value and "
            f"output linears and both feed-forward linears of every main transformer block are quantized to INT8 "
            f"after a group-{CONVROT_GROUPSIZE} Hadamard rotation (ConvRot), with {scales}; the AdaLN projections "
            f"are removed; every other tensor is copied unchanged. See README.md for how the files were made.\n")


def source_folder(model_path: str, local_files_only: bool, subfolder: str = "transformer") -> Path:
    folder = Path(model_path)
    if not folder.is_dir():
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(model_path, allow_patterns=[f"{subfolder}/*", "LICENSE"],
                                        local_files_only=local_files_only))
    return folder / subfolder


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-path", default=MODEL_PATH, help="Original repository ID or local folder.")
    parser.add_argument("--output", type=Path, required=True,
                        help="New root folder; the model goes to ./<subfolder>.")
    parser.add_argument("--subfolder", choices=SUBFOLDERS, default="transformer",
                        help="Transformer to convert: transformer (t2va, fl2va) or transformer_ref (ref2va).")
    parser.add_argument("--device", default="cpu", help="Device for rotation and quantization (cpu or cuda).")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--shard-gb", type=float, default=5.0)
    parser.add_argument("--group-size", type=int, choices=(0, 128), default=0,
                        help="0: one weight scale per output channel (comfy-kitchen kernel); 128: one scale per "
                             "128 input columns on weights and activations (own Triton kernels, better quality).")
    args = parser.parse_args(argv)

    from int8_quant import convert_checkpoint

    source = source_folder(args.model_path, args.local_files_only, args.subfolder)
    agreement = source.parent / "LICENSE"
    if not agreement.is_file():
        parser.error(f"{agreement} is missing: the agreement must accompany the converted weights.")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    record = convert_checkpoint(
        source, args.output / args.subfolder, INT8_TARGETS, exclude=INT8_EXCLUDE,
        convrot_groupsize=CONVROT_GROUPSIZE, device=args.device, shard_bytes=int(args.shard_gb * (1 << 30)),
        provenance={"model": args.model_path, "snapshot": source.parent.name, "subfolder": args.subfolder},
        group_size=args.group_size)
    expected = 6 * int(config["num_layers"])
    if record["counts"]["quantized"] != expected:
        raise RuntimeError(f"Quantized {record['counts']['quantized']} linears, expected {expected}")
    shutil.copyfile(agreement, args.output / LICENSE_FILE)
    (args.output / "NOTICE").write_text(notice_text(args.group_size), encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
