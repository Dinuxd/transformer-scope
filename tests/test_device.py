import pytest
import torch

from transformer_scope.device import resolve_device


def test_auto_selects_an_available_device() -> None:
    selected = resolve_device("auto")
    assert selected.type in {"cpu", "cuda"}
    if selected.type == "cuda":
        assert torch.cuda.is_available()


def test_cpu_can_be_selected_explicitly() -> None:
    assert resolve_device("cpu").type == "cpu"


def test_unknown_device_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown device"):
        resolve_device("quantum")

