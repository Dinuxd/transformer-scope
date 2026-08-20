from pathlib import Path

import pytest

from transformer_scope.advanced import (
    build_analysis_report,
    causal_trace,
    compare_prompts,
    generate_with_trace,
    inspect_neuron,
    layer_token_map,
    scan_neuron_candidates,
)
from transformer_scope.predictor import Predictor


MODEL_PATH = Path(__file__).parents[1] / "models" / "gpt2"
PROMPT = "The capital of France is"


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    return Predictor(MODEL_PATH, device="auto")


def test_generation_scan_records_each_decision_and_layer(predictor: Predictor) -> None:
    report = generate_with_trace(predictor, PROMPT, max_new_tokens=2, top_k=3)
    assert len(report.steps) == 2
    assert report.full_text == PROMPT + report.generated_text
    assert all(len(step.layers) == 13 for step in report.steps)
    assert all(len(step.predictions) == 3 for step in report.steps)


def test_layer_token_map_covers_all_positions_and_layers(predictor: Predictor) -> None:
    report = layer_token_map(predictor, PROMPT, " Paris")
    assert report.layer_count == 13
    assert len(report.cells) == len(report.tokens) * report.layer_count
    assert all(cell.target_rank is not None for cell in report.cells)


def test_neuron_tools_measure_effect_and_remove_hooks(predictor: Predictor) -> None:
    projection = predictor.model.transformer.h[8].mlp.c_proj
    hooks_before = len(projection._forward_pre_hooks)
    report = inspect_neuron(predictor, PROMPT, 8, 10, " Paris", top_k=3)
    scan = scan_neuron_candidates(predictor, PROMPT, 8, " Paris", candidate_count=3)
    assert len(projection._forward_pre_hooks) == hooks_before
    assert len(report.activations) == 5
    assert len(report.ablated_predictions) == 3
    assert len(scan.candidates) == 3
    assert abs(scan.candidates[0].logit_delta) >= abs(scan.candidates[-1].logit_delta)


def test_prompt_comparison_and_causal_trace(predictor: Predictor) -> None:
    comparison = compare_prompts(
        predictor,
        PROMPT,
        "The capital of Germany is",
        " Paris",
    )
    trace = causal_trace(
        predictor,
        PROMPT,
        "The capital of Japan is",
        " Paris",
    )
    assert len(comparison.layers) == 13
    assert all(-1.0 <= layer.cosine_similarity <= 1.0 for layer in comparison.layers)
    assert len(trace.points) == 12
    assert 0 <= trace.strongest_layer < 12


def test_automated_report_has_bounded_evidence_summary(predictor: Predictor) -> None:
    report = build_analysis_report(predictor, PROMPT, " Paris", mode="zero")
    assert len(report.layer_target_probabilities) == 13
    assert report.strongest_head.startswith("L")
    assert len(report.findings) == 5
    assert "inspection rather than naming" in report.findings[-1]


def test_advanced_validation_rejects_unsafe_sizes(predictor: Predictor) -> None:
    with pytest.raises(ValueError, match="between 1 and 64"):
        generate_with_trace(predictor, PROMPT, max_new_tokens=65)
    with pytest.raises(ValueError, match="Neuron"):
        inspect_neuron(predictor, PROMPT, 8, 99999)
