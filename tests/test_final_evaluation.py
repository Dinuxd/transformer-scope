from pathlib import Path

from transformer_scope.benchmark import BenchmarkCase
from transformer_scope.final_evaluation import dataset_fingerprint, run_final_evaluation
from transformer_scope.predictor import Predictor


MODEL_PATH = Path(__file__).parents[1] / "models" / "gpt2"


def test_final_evaluation_fingerprints_sorts_and_adjusts_intervals() -> None:
    predictor = Predictor(MODEL_PATH, device="auto")
    cases = (
        BenchmarkCase("capital", "The capital of France is", " Paris", "locked"),
        BenchmarkCase("control", "Roses are red, violets are", " blue", "locked"),
    )
    candidates = ((11, 2), (3, 11))
    report = run_final_evaluation(
        predictor,
        bootstrap_samples=50,
        cases=cases,
        candidates=candidates,
    )
    assert report.dataset_fingerprint == dataset_fingerprint(cases)
    assert report.case_count == 2
    assert report.candidate_count == 2
    assert report.simultaneous_confidence == 0.975
    assert len(report.results) == 2
    assert report.results[0].specificity_gap <= report.results[1].specificity_gap
