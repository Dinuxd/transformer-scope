"""Locked final evaluation for candidates selected before viewing this dataset."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

from .benchmark import BenchmarkCase, FINAL_TEST_CASES, evaluate_head
from .predictor import Predictor
from .scan import bootstrap_specificity_interval


FROZEN_CANDIDATE_HEADS = (
    (3, 11),
    (6, 1),
    (5, 7),
    (4, 0),
    (10, 0),
    (5, 2),
    (7, 8),
    (11, 3),
    (4, 4),
    (11, 2),
)


def dataset_fingerprint(cases: tuple[BenchmarkCase, ...]) -> str:
    """Return a stable SHA-256 fingerprint proving which exact cases were evaluated."""
    serialized = "\n".join(
        f"{case.split}\t{case.category}\t{case.prompt}\t{case.target}" for case in cases
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FinalCandidateResult:
    layer: int
    head: int
    capital_effect: float
    control_effect: float
    specificity_gap: float
    simultaneous_ci_low: float
    simultaneous_ci_high: float
    passes_adjusted_interval: bool


@dataclass(frozen=True)
class FinalEvaluationReport:
    dataset_fingerprint: str
    case_count: int
    candidate_count: int
    familywise_alpha: float
    simultaneous_confidence: float
    bootstrap_samples: int
    mode: str
    results: tuple[FinalCandidateResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_final_evaluation(
    predictor: Predictor,
    bootstrap_samples: int = 5_000,
    familywise_alpha: float = 0.05,
    seed: int = 41,
    cases: tuple[BenchmarkCase, ...] = FINAL_TEST_CASES,
    candidates: tuple[tuple[int, int], ...] = FROZEN_CANDIDATE_HEADS,
) -> FinalEvaluationReport:
    """Evaluate preselected heads once with Bonferroni-adjusted bootstrap intervals."""
    if not candidates:
        raise ValueError("Final evaluation requires at least one candidate head.")
    if not 0 < familywise_alpha < 1:
        raise ValueError("familywise_alpha must be between 0 and 1.")
    simultaneous_confidence = 1.0 - familywise_alpha / len(candidates)

    results: list[FinalCandidateResult] = []
    for index, (layer, head) in enumerate(candidates):
        benchmark = evaluate_head(predictor, layer, head, "mean", cases)
        ci_low, ci_high = bootstrap_specificity_interval(
            benchmark,
            samples=bootstrap_samples,
            seed=seed + index,
            confidence=simultaneous_confidence,
        )
        results.append(
            FinalCandidateResult(
                layer=layer,
                head=head,
                capital_effect=benchmark.capital_effect,
                control_effect=benchmark.control_effect,
                specificity_gap=benchmark.specificity_gap,
                simultaneous_ci_low=ci_low,
                simultaneous_ci_high=ci_high,
                passes_adjusted_interval=ci_high < 0,
            )
        )

    results.sort(key=lambda result: result.specificity_gap)
    return FinalEvaluationReport(
        dataset_fingerprint=dataset_fingerprint(cases),
        case_count=len(cases),
        candidate_count=len(candidates),
        familywise_alpha=familywise_alpha,
        simultaneous_confidence=simultaneous_confidence,
        bootstrap_samples=bootstrap_samples,
        mode="mean",
        results=tuple(results),
    )

