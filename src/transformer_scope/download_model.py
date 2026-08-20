"""Explicit opt-in downloader for the default open GPT-2 model."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from .paths import default_model_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download an open model for TransformerScope")
    parser.add_argument("--repo", default="openai-community/gpt2")
    parser.add_argument("--destination", type=Path, default=default_model_path())
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    destination = args.destination.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.repo} to {destination}")
    snapshot_download(
        repo_id=args.repo,
        local_dir=destination,
        allow_patterns=(
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
        ),
    )
    print("Download complete. Run `transformer-scope-doctor` to verify the installation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

