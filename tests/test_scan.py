from pathlib import Path

from transformer_scope.benchmark import BenchmarkCase
from transformer_scope.predictor import Predictor
from transformer_scope.scan import scan_all_heads


MODEL_PATH = Path(__file__).parents[1] / "models" / "gpt2"


def test_scan_ranks_candidates_and_bootstraps_selected_head() -> None:
    predictor = Predictor(MODEL_PATH, device="auto")
    cases = (
        BenchmarkCase("capital", "The capital of France is", " Paris", "test"),
        BenchmarkCase("control", "Roses are red, violets are", " blue", "test"),
    )
    candidates = ((0, 7), (11, 2), (6, 3))
    report = scan_all_heads(
        predictor,
        selected_layer=11,
        selected_head=2,
        mode="zero",
        cases=cases,
        bootstrap_samples=50,
        candidate_heads=candidates,
    )
    assert report.total_heads == 3
    assert 1 <= report.selected_rank <= 3
    assert 0 <= report.empirical_percentile <= 100
    assert report.specificity_ci_low <= report.specificity_ci_high
    assert len(report.scores) == 3
