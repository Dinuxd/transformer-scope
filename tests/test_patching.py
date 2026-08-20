from pathlib import Path

import pytest

from transformer_scope.patching import patch_head_output
from transformer_scope.predictor import Predictor


MODEL_PATH = Path(__file__).parents[1] / "models" / "gpt2"


def test_head_output_patch_measures_effect_and_removes_hooks() -> None:
    predictor = Predictor(MODEL_PATH, device="auto")
    projection = predictor.model.transformer.h[3].attn.c_proj
    hooks_before = len(projection._forward_pre_hooks)
    report = patch_head_output(
        predictor,
        source_prompt="The capital of France is",
        target_prompt="The author of Hamlet was",
        layer=3,
        head=11,
        source_answer_token=" Paris",
        target_answer_token=" Shakespeare",
        top_k=3,
    )
    assert len(projection._forward_pre_hooks) == hooks_before
    assert report.source_answer_effect.token == " Paris"
    assert report.target_answer_effect.token == " Shakespeare"
    assert report.kl_patched_from_baseline >= 0
    assert -1 <= report.activation_cosine_similarity <= 1
    assert len(report.patched_predictions) == 3
    assert report.source_answer_effect.patched_probability != pytest.approx(
        report.source_answer_effect.baseline_probability,
        abs=1e-12,
    )
