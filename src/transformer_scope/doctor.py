"""Installation and hardware diagnostics for TransformerScope."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

import torch
import transformers

from .paths import default_model_path
from .predictor import Predictor


REQUIRED_MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check the TransformerScope installation")
    parser.add_argument("--model", type=Path, default=default_model_path())
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--skip-inference", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    failures: list[str] = []
    print("TransformerScope doctor")
    print(f"[ok] Python {platform.python_version()}")
    print(f"[ok] PyTorch {torch.__version__}")
    print(f"[ok] Transformers {transformers.__version__}")
    if torch.cuda.is_available():
        print(f"[ok] CUDA: {torch.cuda.get_device_name(0)}")
    else:
        print("[info] CUDA unavailable; CPU fallback will be used")

    model_path = args.model.expanduser().resolve()
    print(f"[info] Model path: {model_path}")
    for filename in REQUIRED_MODEL_FILES:
        path = model_path / filename
        if path.is_file():
            print(f"[ok] {filename}")
        else:
            failures.append(f"missing model file: {filename}")
            print(f"[fail] {filename}")

    if not failures and not args.skip_inference:
        try:
            report = Predictor(model_path, args.device).predict("The capital of France is", 1)
            prediction = report.predictions[0]
            print(
                f"[ok] Inference on {report.device}: "
                f"{prediction.token!r} at {prediction.probability:.2%}"
            )
        except Exception as error:
            failures.append(f"inference failed: {error}")
            print(f"[fail] Inference: {error}")

    if failures:
        print("\nDoctor found problems:")
        for failure in failures:
            print(f"- {failure}")
        print("Run `transformer-scope-download` or pass --model with a complete local GPT-2 directory.")
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

