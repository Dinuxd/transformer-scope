from pathlib import Path

import pytest

from transformer_scope.attention import inspect_attention, profile_attention_head
from transformer_scope.benchmark import BenchmarkCase
from transformer_scope.predictor import Predictor


MODEL_PATH = Path(__file__).parents[1] / "models" / "gpt2"


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    return Predictor(MODEL_PATH, device="auto")


def test_attention_weights_form_a_causal_distribution(predictor: Predictor) -> None:
    report = inspect_attention(predictor, "The capital of France is", 3, 11)
    assert report.query_position == 4
    assert len(report.sources) == 5
    assert sum(source.weight for source in report.sources) == pytest.approx(1.0, abs=1e-6)
    assert 0 <= report.normalized_entropy <= 1


def test_attention_profile_summarizes_multiple_cases(predictor: Predictor) -> None:
    cases = (
        BenchmarkCase("capital", "The capital of France is", " Paris", "test"),
        BenchmarkCase("control", "Roses are red, violets are", " blue", "test"),
    )
    profile = profile_attention_head(predictor, 3, 11, cases)
    assert len(profile.cases) == 2
    assert 0 <= profile.mean_peak_attention <= 1
    assert 0 <= profile.mean_normalized_entropy <= 1
