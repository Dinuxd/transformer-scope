"""Reproducible behavior benchmarks for attention-head interventions."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any

from .predictor import Predictor


@dataclass(frozen=True)
class BenchmarkCase:
    category: str
    prompt: str
    target: str
    split: str = "discovery"


DEFAULT_CASES = (
    BenchmarkCase("capital", "The capital of France is", " Paris"),
    BenchmarkCase("capital", "The capital of Germany is", " Berlin"),
    BenchmarkCase("capital", "The capital of Italy is", " Rome"),
    BenchmarkCase("capital", "The capital of Japan is", " Tokyo"),
    BenchmarkCase("capital", "The capital of Spain is", " Madrid"),
    BenchmarkCase("capital", "The capital of Portugal is", " Lisbon"),
    BenchmarkCase("capital", "The capital of Australia is", " Canberra"),
    BenchmarkCase("capital", "The capital of Canada is", " Ottawa"),
    BenchmarkCase("control", "The opposite of hot is", " cold"),
    BenchmarkCase("control", "Roses are red, violets are", " blue"),
    BenchmarkCase("control", "A triangle has three", " sides"),
    BenchmarkCase("control", "The first month of the year is", " January"),
    BenchmarkCase("control", "Water freezes at zero degrees", " Celsius"),
    BenchmarkCase("control", "The programming language created by Guido van Rossum is", " Python"),
)


HELD_OUT_COUNTRY_CASES = (
    BenchmarkCase("capital", "The capital of the Netherlands is", " Amsterdam", "heldout_country"),
    BenchmarkCase("capital", "The capital of Austria is", " Vienna", "heldout_country"),
    BenchmarkCase("capital", "The capital of Greece is", " Athens", "heldout_country"),
    BenchmarkCase("capital", "The capital of Norway is", " Oslo", "heldout_country"),
    BenchmarkCase("capital", "The capital of Sweden is", " Stockholm", "heldout_country"),
    BenchmarkCase("capital", "The capital of Finland is", " Helsinki", "heldout_country"),
    BenchmarkCase("capital", "The capital of Denmark is", " Copenhagen", "heldout_country"),
    BenchmarkCase("capital", "The capital of Belgium is", " Brussels", "heldout_country"),
)


PARAPHRASE_CASES = (
    BenchmarkCase("capital", "France's capital city is", " Paris", "paraphrase"),
    BenchmarkCase("capital", "Germany's capital city is", " Berlin", "paraphrase"),
    BenchmarkCase("capital", "Italy has its capital in", " Rome", "paraphrase"),
    BenchmarkCase("capital", "Japan's capital city is", " Tokyo", "paraphrase"),
    BenchmarkCase("capital", "Spain's national capital is", " Madrid", "paraphrase"),
    BenchmarkCase("capital", "Portugal's capital city is", " Lisbon", "paraphrase"),
    BenchmarkCase("capital", "Australia's capital city is", " Canberra", "paraphrase"),
    BenchmarkCase("capital", "Canada's capital city is", " Ottawa", "paraphrase"),
)


HELD_OUT_CONTROL_CASES = (
    BenchmarkCase("control", "Two plus two equals", " four", "heldout_control"),
    BenchmarkCase("control", "Hamlet was written by", " Shakespeare", "heldout_control"),
    BenchmarkCase("control", "Humans need food, water, and", " oxygen", "heldout_control"),
    BenchmarkCase("control", "The largest ocean is the", " Pacific", "heldout_control"),
    BenchmarkCase("control", "A week contains", " seven", "heldout_control"),
    BenchmarkCase("control", "Grass is usually", " green", "heldout_control"),
)


VALIDATION_CASES = HELD_OUT_COUNTRY_CASES + PARAPHRASE_CASES + HELD_OUT_CONTROL_CASES
ALL_CASES = DEFAULT_CASES + VALIDATION_CASES


# Frozen after L11H2 and the top-ten candidate list were selected. These cases must not
# be edited in response to final-evaluation results; create a versioned new suite instead.
FINAL_TEST_CASES = (
    BenchmarkCase("capital", "Switzerland has its capital at", " Bern", "final_capital"),
    BenchmarkCase("capital", "Ireland's national capital is", " Dublin", "final_capital"),
    BenchmarkCase("capital", "Poland is governed from its capital,", " Warsaw", "final_capital"),
    BenchmarkCase("capital", "The seat of government in the Czech Republic is", " Prague", "final_capital"),
    BenchmarkCase("capital", "Hungary's capital city is", " Budapest", "final_capital"),
    BenchmarkCase("capital", "Egypt's capital city is", " Cairo", "final_capital"),
    BenchmarkCase("capital", "Russia is governed from its capital,", " Moscow", "final_capital"),
    BenchmarkCase("capital", "China's national capital is", " Beijing", "final_capital"),
    BenchmarkCase("capital", "Turkey has its capital in", " Ankara", "final_capital"),
    BenchmarkCase("capital", "Peru's capital city is", " Lima", "final_capital"),
    BenchmarkCase("capital", "Chile is governed from its capital,", " Santiago", "final_capital"),
    BenchmarkCase("capital", "Thailand's national capital is", " Bangkok", "final_capital"),
    BenchmarkCase("control", "The author of Hamlet was", " Shakespeare", "final_control"),
    BenchmarkCase("control", "The largest planet in our solar system is", " Jupiter", "final_control"),
    BenchmarkCase("control", "The world's tallest mountain is Mount", " Everest", "final_control"),
    BenchmarkCase("control", "The currency used in Japan is the", " yen", "final_control"),
    BenchmarkCase("control", "The primary language spoken in Brazil is", " Portuguese", "final_control"),
    BenchmarkCase("control", "Einstein developed the theory of", " relativity", "final_control"),
    BenchmarkCase("control", "The first person on the Moon was Neil", " Armstrong", "final_control"),
    BenchmarkCase("control", "The company that created the iPhone is", " Apple", "final_control"),
    BenchmarkCase("control", "The planet known as the Red Planet is", " Mars", "final_control"),
    BenchmarkCase("control", "The ocean between Africa and Australia is the", " Indian", "final_control"),
    BenchmarkCase("control", "Indonesia's largest city is", " Jakarta", "final_control"),
    BenchmarkCase("control", "South Korea's largest city is", " Seoul", "final_control"),
)

BENCHMARK_SUITES = {
    "discovery": DEFAULT_CASES,
    "validation": VALIDATION_CASES,
    "all": ALL_CASES,
    "final": FINAL_TEST_CASES,
}


@dataclass(frozen=True)
class CaseResult:
    category: str
    split: str
    prompt: str
    target: str
    baseline_probability: float
    ablated_probability: float
    probability_delta: float
    logit_delta: float
    log_probability_delta: float


@dataclass(frozen=True)
class HeadBenchmark:
    layer: int
    head: int
    mode: str
    cases: tuple[CaseResult, ...]

    def mean_log_probability_effect(self, category: str) -> float:
        effects = [case.log_probability_delta for case in self.cases if case.category == category]
        return mean(effects)

    @property
    def split_effects(self) -> dict[str, float]:
        splits = sorted({case.split for case in self.cases})
        return {
            split: mean(
                case.log_probability_delta for case in self.cases if case.split == split
            )
            for split in splits
        }

    @property
    def capital_effect(self) -> float:
        return self.mean_log_probability_effect("capital")

    @property
    def control_effect(self) -> float:
        return self.mean_log_probability_effect("control")

    @property
    def specificity_gap(self) -> float:
        """Negative means capitals were suppressed more than unrelated controls."""
        return self.capital_effect - self.control_effect


@dataclass(frozen=True)
class BenchmarkReport:
    selected: HeadBenchmark
    random_controls: tuple[HeadBenchmark, ...]
    seed: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["selected"]["capital_effect"] = self.selected.capital_effect
        data["selected"]["control_effect"] = self.selected.control_effect
        data["selected"]["specificity_gap"] = self.selected.specificity_gap
        data["selected"]["split_effects"] = self.selected.split_effects
        for serialized, result in zip(data["random_controls"], self.random_controls, strict=True):
            serialized["capital_effect"] = result.capital_effect
            serialized["control_effect"] = result.control_effect
            serialized["specificity_gap"] = result.specificity_gap
            serialized["split_effects"] = result.split_effects
        return data


def evaluate_head(
    predictor: Predictor,
    layer: int,
    head: int,
    mode: str,
    cases: tuple[BenchmarkCase, ...] = DEFAULT_CASES,
) -> HeadBenchmark:
    results: list[CaseResult] = []
    for case in cases:
        experiment = predictor.ablate_head(
            case.prompt,
            layer=layer,
            head=head,
            target_token=case.target,
            top_k=1,
            mode=mode,
        )
        baseline = max(experiment.target.probability, 1e-45)
        ablated = max(experiment.ablated_target.probability, 1e-45)
        results.append(
            CaseResult(
                category=case.category,
                split=case.split,
                prompt=case.prompt,
                target=case.target,
                baseline_probability=experiment.target.probability,
                ablated_probability=experiment.ablated_target.probability,
                probability_delta=experiment.probability_delta,
                logit_delta=experiment.logit_delta,
                log_probability_delta=math.log(ablated) - math.log(baseline),
            )
        )
    return HeadBenchmark(layer=layer, head=head, mode=mode, cases=tuple(results))


def run_benchmark(
    predictor: Predictor,
    layer: int,
    head: int,
    mode: str = "mean",
    random_control_count: int = 5,
    seed: int = 17,
    cases: tuple[BenchmarkCase, ...] = DEFAULT_CASES,
) -> BenchmarkReport:
    if random_control_count < 0:
        raise ValueError("random_control_count cannot be negative.")
    predictor._validate_head(layer, head)
    selected = evaluate_head(predictor, layer, head, mode, cases)

    candidates = [
        (candidate_layer, candidate_head)
        for candidate_layer in range(int(predictor.model.config.n_layer))
        for candidate_head in range(int(predictor.model.config.n_head))
        if (candidate_layer, candidate_head) != (layer, head)
    ]
    if random_control_count > len(candidates):
        raise ValueError(f"At most {len(candidates)} random control heads are available.")
    rng = random.Random(seed)
    chosen = rng.sample(candidates, random_control_count)
    controls = tuple(
        evaluate_head(predictor, control_layer, control_head, mode, cases)
        for control_layer, control_head in chosen
    )
    return BenchmarkReport(selected=selected, random_controls=controls, seed=seed)
