"""Convert the LTX-2.3 distilled video transformer locally to INT8 W8A8 (generic `kernels.int8_quant` module).

The four projections (`to_q`, `to_k`, `to_v`, `to_out.0`) of the six attentions of every transformer block (video and
audio self-attention, text cross-attention, audio-to-video and video-to-audio attention) and the two linears of both
feed-forwards (1344 linears for the 48 blocks) become INT8 weights rotated by group-256 Hadamard matrices with one
float32 scale per output channel and 128 input columns. The attention gate logits, the time and prompt modulation
projections and the input/output projections stay BF16; every other tensor is copied. The result is
`<output>/transformer`, loaded by `run_dynamic_modular_vmm_distilled.py --int8-transformer <output>`.

This is an experimental local conversion; it writes no distribution files.

    python -B scripts/ltx2_video/convert_int8_transformer.py --output F:/models/LTX-2.3-Distilled-1.1-int8-g128
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_PATH = "OzzyGT/LTX-2.3-Distilled-1.1"
# Module names of the quantized linears, as full-match regular expressions.
INT8_TARGETS = (
    r"transformer_blocks\.\d+\.(attn1|attn2|audio_attn1|audio_attn2|audio_to_video_attn|video_to_audio_attn)"
    r"\.(to_q|to_k|to_v|to_out\.0)",
    r"transformer_blocks\.\d+\.(ff|audio_ff)\.net\.(0\.proj|2)",
)
LINEARS_PER_BLOCK = 6 * 4 + 2 * 2


def source_folder(model_path: str, local_files_only: bool) -> Path:
    folder = Path(model_path)
    if not folder.is_dir():
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(model_path, allow_patterns=["transformer/*"],
                                        local_files_only=local_files_only))
    return folder / "transformer"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-path", default=MODEL_PATH, help="Original repository ID or local folder.")
    parser.add_argument("--output", type=Path, required=True, help="New root folder; the model goes to ./transformer.")
    parser.add_argument("--device", default="cpu", help="Device for rotation and quantization (cpu or cuda).")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--shard-gb", type=float, default=5.0)
    args = parser.parse_args(argv)

    from kernels.int8_quant import convert_checkpoint

    source = source_folder(args.model_path, args.local_files_only)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    provenance = {"model": args.model_path, "snapshot": source.parent.name, "subfolder": "transformer"}
    if not Path(args.model_path).is_dir():
        # A Hub download: record the repository path, not the local cache folder, so the record can be shared.
        provenance["folder"] = f"{args.model_path}/transformer"
    record = convert_checkpoint(source, args.output / "transformer", INT8_TARGETS, device=args.device,
                                shard_bytes=int(args.shard_gb * (1 << 30)), provenance=provenance)
    expected = LINEARS_PER_BLOCK * int(config["num_layers"])
    if record["counts"]["quantized"] != expected:
        raise RuntimeError(f"Quantized {record['counts']['quantized']} linears, expected {expected}")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
