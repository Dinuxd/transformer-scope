from pathlib import Path

from transformer_scope.predictor import Predictor
from transformer_scope.prompt_scan import scan_prompt_heads


MODEL_PATH = Path(__file__).parents[1] / "models" / "gpt2"


def test_prompt_scan_measures_and_extremizes_candidate_heads() -> None:
    predictor = Predictor(MODEL_PATH, device="auto")
    candidates = ((0, 7), (3, 11), (11, 2))
    report = scan_prompt_heads(
        predictor,
        "The capital of France is",
        target_token=" Paris",
        mode="mean",
        candidate_heads=candidates,
    )
    assert report.target_token == " Paris"
    assert len(report.effects) == 3
    assert report.strongest_negative.probability_delta == min(
        effect.probability_delta for effect in report.effects
    )
    assert report.strongest_positive.probability_delta == max(
        effect.probability_delta for effect in report.effects
    )
    assert report.maximum_absolute_effect >= 0
