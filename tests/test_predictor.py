from pathlib import Path

import pytest

from transformer_scope.predictor import Predictor


MODEL_PATH = Path(__file__).parents[1] / "models" / "gpt2"


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    return Predictor(MODEL_PATH, device="auto")


def test_predict_returns_ranked_probabilities(predictor: Predictor) -> None:
    report = predictor.predict("The capital of France is", top_k=5)
    assert len(report.predictions) == 5
    assert report.predictions[0].probability >= report.predictions[-1].probability
    assert all(0.0 <= item.probability <= 1.0 for item in report.predictions)
    assert report.input_tokens
    assert all("Ġ" not in token for token in report.input_tokens)


def test_layer_trace_includes_embedding_and_transformer_blocks(predictor: Predictor) -> None:
    report = predictor.predict("Paris is the capital of", top_k=2, include_layers=True)
    assert len(report.layers) == predictor.model.config.n_layer + 1
    assert all(len(layer.predictions) == 2 for layer in report.layers)
    for traced, final in zip(
        report.layers[-1].predictions,
        report.predictions,
        strict=True,
    ):
        assert traced.token_id == final.token_id
        assert traced.probability == pytest.approx(final.probability, abs=5e-6)


def test_empty_prompt_is_rejected(predictor: Predictor) -> None:
    with pytest.raises(ValueError, match="Prompt"):
        predictor.predict("   ")


def test_head_ablation_changes_output_and_removes_hook(predictor: Predictor) -> None:
    projection = predictor.model.transformer.h[10].attn.c_proj
    hooks_before = len(projection._forward_pre_hooks)
    report = predictor.ablate_head(
        "The capital of France is",
        layer=10,
        head=4,
        target_token=" Paris",
        top_k=3,
    )
    assert len(projection._forward_pre_hooks) == hooks_before
    assert report.target.token == " Paris"
    assert report.ablated_target.probability != pytest.approx(report.target.probability, abs=1e-9)
    assert len(report.ablated_predictions) == 3


def test_invalid_head_is_rejected(predictor: Predictor) -> None:
    with pytest.raises(ValueError, match="Head"):
        predictor.ablate_head("Hello", layer=0, head=99)


def test_mean_ablation_is_calibrated_cached_and_cleans_up_hooks(predictor: Predictor) -> None:
    calibration = ("A short calibration sentence.", "Another ordinary sentence.")
    projections = [block.attn.c_proj for block in predictor.model.transformer.h]
    hooks_before = [len(projection._forward_pre_hooks) for projection in projections]
    report = predictor.ablate_head(
        "The capital of Germany is",
        layer=0,
        head=7,
        target_token=" Berlin",
        top_k=2,
        mode="mean",
        calibration_prompts=calibration,
    )
    assert report.mode == "mean"
    assert calibration in predictor._calibration_cache
    assert [len(projection._forward_pre_hooks) for projection in projections] == hooks_before
