"""Compute-device selection utilities."""

from __future__ import annotations

import torch


VALID_DEVICES = {"auto", "cpu", "cuda"}


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve a user-facing device name to an available torch device."""
    requested = requested.lower()
    if requested not in VALID_DEVICES:
        choices = ", ".join(sorted(VALID_DEVICES))
        raise ValueError(f"Unknown device {requested!r}. Choose one of: {choices}.")

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA GPU.")
    return torch.device(requested)


def describe_device(device: torch.device) -> str:
    """Return a readable description for CLI output and experiment metadata."""
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(device)})"
    return device.type

