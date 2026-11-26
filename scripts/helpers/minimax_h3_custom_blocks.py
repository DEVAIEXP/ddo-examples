"""Trusted MiniMax-H3 custom-code loading only; runners retain visible phase orchestration."""

from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Local checkout until the custom-block repository is published; then a Hub ID at a reviewed revision.
DEFAULT_SOURCE = ROOT / "modular_diffusers" / "custom_blocks" / "minimax_h3"
REQUIRED_EXPORTS = (
    "MiniMaxH3TextEncoderStep",
    "MiniMaxH3NoKeyframeAnchorsStep",
    "MiniMaxH3PrepareLayoutStep",
    "MiniMaxH3PrepareLatentsStep",
    "MiniMaxH3SetTimestepsStep",
    "MiniMaxH3DenoiseStep",
    "MiniMaxH3AfterDenoiseStep",
    "MiniMaxH3VideoDecodeStep",
    "MiniMaxH3AudioDecodeStep",
    "MiniMaxH3Transformer3DModel",
    "AutoencoderKLMiniMaxH3",
    "AutoencoderKLMiniMaxH3Audio",
    "MiniMaxH3Scheduler",
)


def add_custom_blocks_arguments(parser):
    parser.add_argument("--custom-blocks", default=str(DEFAULT_SOURCE),
                        help="Trusted Hub code repository or local MiniMax-H3 custom-block checkout.")
    parser.add_argument("--custom-blocks-revision", help="Hub code revision (prefer a published commit SHA).")


def load_custom_blocks(args):
    """Resolve the code once, then take every stage and model class from that trusted namespace."""
    from diffusers import ModularPipelineBlocks
    from huggingface_hub import snapshot_download

    source = Path(args.custom_blocks)
    local = source.is_dir()
    if not local:
        # Snapshot paths avoid dotted repository IDs becoming Python package names.
        source = Path(snapshot_download(repo_id=args.custom_blocks, revision=args.custom_blocks_revision,
                                        allow_patterns=["*.py", "*.json"], local_files_only=args.local_files_only))
    elif args.custom_blocks_revision:
        raise ValueError("--custom-blocks-revision applies only to Hub repositories")
    if not (source / "modular_config.json").is_file():
        raise FileNotFoundError(f"MiniMax-H3 custom blocks are missing modular_config.json in {source}")
    blocks = ModularPipelineBlocks.from_pretrained(str(source), trust_remote_code=True,
                                                   local_files_only=args.local_files_only)
    module = import_module(type(blocks).__module__)
    for name in REQUIRED_EXPORTS:
        if not hasattr(module, name):
            raise ImportError(f"Trusted MiniMax-H3 custom blocks do not export {name}")
    git_head = None
    if local and (source / ".git").exists():
        import subprocess

        git_head = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True,
                                  text=True, check=False).stdout.strip() or None
    metadata = {
        "repository": args.custom_blocks,
        "requested_revision": args.custom_blocks_revision,
        "resolved_revision": source.name if not local and source.parent.name == "snapshots" else git_head,
        "resolved_path": str(source),
        "source": "local" if local else "hub_snapshot",
        "trust_remote_code": True,
    }
    return module, metadata
