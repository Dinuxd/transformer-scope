from pathlib import Path

import pytest

from transformer_scope.predictor import Predictor


MODEL_PATH = Path(__file__).parents[1] / "models" / "gpt2"


def test_mean_mlp_ablation_changes_target_and_cleans_up_hooks() -> None:
    predictor = Predictor(MODEL_PATH, device="auto")
    mlp = predictor.model.transformer.h[9].mlp
    hooks_before = len(mlp._forward_hooks)
    calibration = ("A neutral calibration sentence.", "A second ordinary sentence.")
    report = predictor.ablate_mlp(
        "The capital of France is",
        layer=9,
        target_token=" Paris",
        top_k=3,
        mode="mean",
        calibration_prompts=calibration,
    )
    assert report.mode == "mean"
    assert report.target.token == " Paris"
    assert report.ablated_target.probability != pytest.approx(
        report.target.probability,
        abs=1e-10,
    )
    assert calibration in predictor._mlp_calibration_cache
    assert len(mlp._forward_hooks) == hooks_before


def test_invalid_mlp_layer_is_rejected() -> None:
    predictor = Predictor(MODEL_PATH, device="auto")
    with pytest.raises(ValueError, match="Layer"):
        predictor.ablate_mlp("Hello", layer=99)
