from pathlib import Path

from transformer_scope.predictor import Predictor
from transformer_scope.relationship_patching import RelationshipPair, run_relationship_benchmark


MODEL_PATH = Path(__file__).parents[1] / "models" / "gpt2"


def test_relationship_benchmark_runs_both_directions_and_random_control() -> None:
    predictor = Predictor(MODEL_PATH, device="auto")
    pairs = (
        RelationshipPair(
            "Japan",
            "capital",
            "The capital of Japan is",
            " Tokyo",
            "currency",
            "The currency of Japan is the",
            " yen",
        ),
    )
    report = run_relationship_benchmark(
        predictor,
        layer=3,
        head=11,
        random_control_count=1,
        pairs=pairs,
    )
    assert report.pair_count == 1
    assert len(report.selected.directions) == 2
    assert len(report.random_controls) == 1
    assert 0 <= report.selected.successful_direction_fraction <= 1
    assert report.to_dict()["selected"]["layer"] == 3
