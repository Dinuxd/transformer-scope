from pathlib import Path
import re

import pytest

from transformer_scope.predictor import Predictor
from transformer_scope.server import STATIC_FILES, WEB_ROOT
from transformer_scope.web_api import APIError, DashboardAPI


MODEL_PATH = Path(__file__).parents[1] / "models" / "gpt2"


@pytest.fixture(scope="module")
def api() -> DashboardAPI:
    return DashboardAPI(Predictor(MODEL_PATH, device="auto"))


def test_static_dashboard_assets_exist() -> None:
    assert all((WEB_ROOT / filename).is_file() for filename in set(STATIC_FILES.values()))


def test_dashboard_script_only_references_existing_elements() -> None:
    html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
    html_ids = set(re.findall(r'id="([^"]+)"', html))
    script_ids = set(re.findall(r'\$\("([^"]+)"\)', script))
    assert script_ids
    assert script_ids <= html_ids
    assert {
        "generationButton",
        "layerMapButton",
        "neuronButton",
        "comparisonButton",
        "traceButton",
        "reportButton",
        "saveSessionButton",
        "exportButton",
    } <= html_ids


def test_status_and_dashboard_analysis_routes(api: DashboardAPI) -> None:
    status = api.status()
    assert status["api_schema"] == 3
    assert status["app_version"] == "1.2.0"
    assert status["layers"] == 12
    assert status["heads"] == 12

    prediction = api.handle(
        "/api/predict",
        {"prompt": "The capital of France is", "top_k": 3, "include_layers": True},
    )
    assert len(prediction["predictions"]) == 3
    assert len(prediction["layers"]) == 13

    attention = api.handle(
        "/api/attention",
        {"prompt": "The capital of France is", "layer": 3, "head": 11},
    )
    assert sum(source["weight"] for source in attention["sources"]) == pytest.approx(1.0)

    ablation = api.handle(
        "/api/ablate",
        {
            "prompt": "The capital of France is",
            "layer": 11,
            "head": 2,
            "target": " Paris",
            "mode": "mean",
            "top_k": 3,
        },
    )
    assert ablation["mode"] == "mean"
    assert len(ablation["ablated_predictions"]) == 3


def test_dashboard_rejects_invalid_requests(api: DashboardAPI) -> None:
    with pytest.raises(APIError, match="non-empty"):
        api.handle("/api/predict", {"prompt": ""})
    with pytest.raises(APIError, match="between"):
        api.handle("/api/attention", {"prompt": "Hello", "layer": 99, "head": 0})


def test_dashboard_advanced_routes(api: DashboardAPI) -> None:
    generation = api.handle(
        "/api/generate",
        {"prompt": "The capital of France is", "max_new_tokens": 1, "top_k": 2},
    )
    assert len(generation["steps"]) == 1

    layer_map = api.handle(
        "/api/layer-map",
        {"prompt": "The capital of France is", "target": " Paris"},
    )
    assert len(layer_map["cells"]) == 65

    neuron = api.handle(
        "/api/neuron",
        {"prompt": "The capital of France is", "layer": 8, "neuron": 10, "target": " Paris"},
    )
    assert neuron["neuron_count"] == 3072

    comparison = api.handle(
        "/api/compare",
        {
            "first_prompt": "The capital of France is",
            "second_prompt": "The capital of Germany is",
            "target": " Paris",
        },
    )
    assert len(comparison["layers"]) == 13

    trace = api.handle(
        "/api/causal-trace",
        {
            "clean_prompt": "The capital of France is",
            "corrupted_prompt": "The capital of Japan is",
            "target": " Paris",
            "token_position": -1,
        },
    )
    assert len(trace["points"]) == 12


def test_dashboard_uses_transformer_scope_brand_and_blue_theme() -> None:
    html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    css = (WEB_ROOT / "styles.css").read_text(encoding="utf-8")
    javascript = (WEB_ROOT / "app.js").read_text(encoding="utf-8")

    assert "TransformerScope" in html
    assert "GPT-2 INTERPRETABILITY WORKBENCH" in html
    assert "Inspect logits, attention, activations, and causal interventions." in html
    assert "--blue:" in css
    assert "--blue-bright:" in css
    assert "/api/analysis-report" in javascript

    active_product_text = "\n".join((html, css, javascript)).lower()
    for retired_term in ("llm-mri", "brain scanner", "medical", "neon green"):
        assert retired_term not in active_product_text
