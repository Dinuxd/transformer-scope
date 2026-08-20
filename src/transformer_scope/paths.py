"""Runtime path resolution that works from source checkouts and installed wheels."""

from __future__ import annotations

import os
from pathlib import Path


def default_model_path() -> Path:
    """Resolve TRANSFORMER_SCOPE_MODEL, cwd/models/gpt2, then the source-tree model path."""
    configured = os.environ.get("TRANSFORMER_SCOPE_MODEL")
    if configured:
        return Path(configured).expanduser().resolve()
    working_directory_candidate = Path.cwd() / "models" / "gpt2"
    if working_directory_candidate.exists():
        return working_directory_candidate.resolve()
    source_candidate = Path(__file__).resolve().parents[2] / "models" / "gpt2"
    if source_candidate.exists():
        return source_candidate
    return working_directory_candidate.resolve()

