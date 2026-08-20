"""Exhaustive attention-head ranking and uncertainty estimation."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any

from .benchmark import BenchmarkCase, DEFAULT_CASES, HeadBenchmark, evaluate_head
from .predictor import Predictor


@dataclass(frozen=True)
class HeadScore:
    layer: int
    head: int
    capital_effect: float
    control_effect: float
    specificity_gap: float


@dataclass(frozen=True)
class ExhaustiveScanReport:
    selected: HeadScore
    selected_rank: int
    total_heads: int
    empirical_percentile: float
    specificity_ci_low: float
    specificity_ci_high: float
    bootstrap_samples: int
    seed: int
    scores: tuple[HeadScore, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _score(result: HeadBenchmark) -> HeadScore:
    return HeadScore(
        layer=result.layer,
        head=result.head,
        capital_effect=result.capital_effect,
        control_effect=result.control_effect,
        specificity_gap=result.specificity_gap,
    )


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def bootstrap_specificity_interval(
    result: HeadBenchmark,
    samples: int = 2_000,
    seed: int = 17,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Bootstrap a 95% interval for capital-minus-control log-probability effect."""
    if samples < 1:
        raise ValueError("bootstrap samples must be at least 1.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1.")
    capital = [case.log_probability_delta for case in result.cases if case.category == "capital"]
    control = [case.log_probability_delta for case in result.cases if case.category == "control"]
    if not capital or not control:
        raise ValueError("Bootstrap requires at least one capital and one control case.")

    rng = random.Random(seed)
    gaps: list[float] = []
    for _ in range(samples):
        capital_sample = [rng.choice(capital) for _ in capital]
        control_sample = [rng.choice(control) for _ in control]
        gaps.append(mean(capital_sample) - mean(control_sample))
    tail = (1.0 - confidence) / 2.0
    return _percentile(gaps, tail), _percentile(gaps, 1.0 - tail)


def scan_all_heads(
    predictor: Predictor,
    selected_layer: int,
    selected_head: int,
    mode: str = "mean",
    cases: tuple[BenchmarkCase, ...] = DEFAULT_CASES,
    bootstrap_samples: int = 2_000,
    seed: int = 17,
    candidate_heads: tuple[tuple[int, int], ...] | None = None,
) -> ExhaustiveScanReport:
    """Evaluate and rank every requested head by capital-vs-control specificity."""
    predictor._validate_head(selected_layer, selected_head)
    if candidate_heads is None:
        candidate_heads = tuple(
            (layer, head)
            for layer in range(int(predictor.model.config.n_layer))
            for head in range(int(predictor.model.config.n_head))
        )
    if (selected_layer, selected_head) not in candidate_heads:
        raise ValueError("The selected head must be included in candidate_heads.")

    evaluated: list[tuple[HeadScore, HeadBenchmark]] = []
    for layer, head in candidate_heads:
        predictor._validate_head(layer, head)
        result = evaluate_head(predictor, layer, head, mode, cases)
        evaluated.append((_score(result), result))

    ranked = sorted(evaluated, key=lambda item: item[0].specificity_gap)
    selected_index = next(
        index
        for index, (score, _) in enumerate(ranked)
        if (score.layer, score.head) == (selected_layer, selected_head)
    )
    selected_score, selected_result = ranked[selected_index]
    rank = selected_index + 1
    total = len(ranked)
    percentile = 100.0 if total == 1 else 100.0 * (total - rank) / (total - 1)
    ci_low, ci_high = bootstrap_specificity_interval(
        selected_result,
        samples=bootstrap_samples,
        seed=seed,
    )
    return ExhaustiveScanReport(
        selected=selected_score,
        selected_rank=rank,
        total_heads=total,
        empirical_percentile=percentile,
        specificity_ci_low=ci_low,
        specificity_ci_high=ci_high,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
        scores=tuple(score for score, _ in ranked),
    )
