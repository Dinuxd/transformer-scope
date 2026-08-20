from pathlib import Path

from transformer_scope.benchmark import BenchmarkCase, run_benchmark
from transformer_scope.predictor import Predictor


MODEL_PATH = Path(__file__).parents[1] / "models" / "gpt2"


def test_benchmark_compares_selected_and_random_head() -> None:
    predictor = Predictor(MODEL_PATH, device="auto")
    cases = (
        BenchmarkCase("capital", "The capital of France is", " Paris"),
        BenchmarkCase("control", "Roses are red, violets are", " blue"),
    )
    report = run_benchmark(
        predictor,
        layer=0,
        head=7,
        mode="zero",
        random_control_count=1,
        seed=17,
        cases=cases,
    )
    assert report.selected.layer == 0
    assert report.selected.head == 7
    assert len(report.selected.cases) == 2
    assert len(report.random_controls) == 1
    serialized = report.to_dict()
    assert "specificity_gap" in serialized["selected"]
    assert serialized["selected"]["split_effects"] == {
        "discovery": report.selected.split_effects["discovery"]
    }
