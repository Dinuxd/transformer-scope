"""Controlled same-subject, different-relationship activation-patching benchmarks."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any

from .patching import patch_head_output
from .predictor import Predictor


@dataclass(frozen=True)
class RelationshipPair:
    subject: str
    relation_a: str
    prompt_a: str
    answer_a: str
    relation_b: str
    prompt_b: str
    answer_b: str


RELATIONSHIP_PAIRS = (
    RelationshipPair("Japan", "capital", "The capital of Japan is", " Tokyo", "currency", "The currency of Japan is the", " yen"),
    RelationshipPair("China", "capital", "The capital of China is", " Beijing", "currency", "The currency of China is the", " yuan"),
    RelationshipPair("Britain", "capital", "The capital of Britain is", " London", "currency", "The currency of Britain is the", " pound"),
    RelationshipPair("France", "capital", "The capital of France is", " Paris", "language", "The primary language of France is", " French"),
    RelationshipPair("Germany", "capital", "The capital of Germany is", " Berlin", "language", "The primary language of Germany is", " German"),
    RelationshipPair("Italy", "capital", "The capital of Italy is", " Rome", "language", "The primary language of Italy is", " Italian"),
    RelationshipPair("Spain", "capital", "The capital of Spain is", " Madrid", "language", "The primary language of Spain is", " Spanish"),
    RelationshipPair("Portugal", "capital", "The capital of Portugal is", " Lisbon", "language", "The primary language of Portugal is", " Portuguese"),
)


@dataclass(frozen=True)
class DirectionalPatchResult:
    subject: str
    source_relation: str
    target_relation: str
    source_answer: str
    target_answer: str
    source_transfer_log_probability: float
    target_answer_log_probability: float
    transfer_contrast: float
    kl_divergence: float
    activation_cosine_similarity: float


@dataclass(frozen=True)
class HeadRelationshipResult:
    layer: int
    head: int
    directions: tuple[DirectionalPatchResult, ...]
    mean_source_transfer: float
    mean_target_answer_effect: float
    mean_transfer_contrast: float
    successful_direction_fraction: float
    mean_kl_divergence: float


@dataclass(frozen=True)
class RelationshipBenchmarkReport:
    selected: HeadRelationshipResult
    random_controls: tuple[HeadRelationshipResult, ...]
    pair_count: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _log_probability_delta(baseline: float, patched: float) -> float:
    return math.log(max(patched, 1e-45)) - math.log(max(baseline, 1e-45))


def evaluate_relationship_head(
    predictor: Predictor,
    layer: int,
    head: int,
    pairs: tuple[RelationshipPair, ...] = RELATIONSHIP_PAIRS,
) -> HeadRelationshipResult:
    """Patch each relationship pair in both directions for one attention head."""
    if not pairs:
        raise ValueError("Relationship benchmark requires at least one prompt pair.")
    directions: list[DirectionalPatchResult] = []
    for pair in pairs:
        ordered_directions = (
            (
                pair.relation_a,
                pair.prompt_a,
                pair.answer_a,
                pair.relation_b,
                pair.prompt_b,
                pair.answer_b,
            ),
            (
                pair.relation_b,
                pair.prompt_b,
                pair.answer_b,
                pair.relation_a,
                pair.prompt_a,
                pair.answer_a,
            ),
        )
        for (
            source_relation,
            source_prompt,
            source_answer,
            target_relation,
            target_prompt,
            target_answer,
        ) in ordered_directions:
            patch = patch_head_output(
                predictor,
                source_prompt=source_prompt,
                target_prompt=target_prompt,
                layer=layer,
                head=head,
                source_answer_token=source_answer,
                target_answer_token=target_answer,
                top_k=1,
            )
            source_transfer = _log_probability_delta(
                patch.source_answer_effect.baseline_probability,
                patch.source_answer_effect.patched_probability,
            )
            target_effect = _log_probability_delta(
                patch.target_answer_effect.baseline_probability,
                patch.target_answer_effect.patched_probability,
            )
            directions.append(
                DirectionalPatchResult(
                    subject=pair.subject,
                    source_relation=source_relation,
                    target_relation=target_relation,
                    source_answer=source_answer,
                    target_answer=target_answer,
                    source_transfer_log_probability=source_transfer,
                    target_answer_log_probability=target_effect,
                    transfer_contrast=source_transfer - target_effect,
                    kl_divergence=patch.kl_patched_from_baseline,
                    activation_cosine_similarity=patch.activation_cosine_similarity,
                )
            )

    successful = sum(
        direction.source_transfer_log_probability > 0
        and direction.target_answer_log_probability < 0
        for direction in directions
    )
    return HeadRelationshipResult(
        layer=layer,
        head=head,
        directions=tuple(directions),
        mean_source_transfer=mean(
            direction.source_transfer_log_probability for direction in directions
        ),
        mean_target_answer_effect=mean(
            direction.target_answer_log_probability for direction in directions
        ),
        mean_transfer_contrast=mean(direction.transfer_contrast for direction in directions),
        successful_direction_fraction=successful / len(directions),
        mean_kl_divergence=mean(direction.kl_divergence for direction in directions),
    )


def run_relationship_benchmark(
    predictor: Predictor,
    layer: int,
    head: int,
    random_control_count: int = 5,
    seed: int = 23,
    pairs: tuple[RelationshipPair, ...] = RELATIONSHIP_PAIRS,
) -> RelationshipBenchmarkReport:
    """Compare a selected head's relationship transfer with random heads."""
    predictor._validate_head(layer, head)
    if random_control_count < 0:
        raise ValueError("random_control_count cannot be negative.")
    candidates = [
        (candidate_layer, candidate_head)
        for candidate_layer in range(int(predictor.model.config.n_layer))
        for candidate_head in range(int(predictor.model.config.n_head))
        if (candidate_layer, candidate_head) != (layer, head)
    ]
    if random_control_count > len(candidates):
        raise ValueError(f"At most {len(candidates)} random control heads are available.")
    selected = evaluate_relationship_head(predictor, layer, head, pairs)
    rng = random.Random(seed)
    controls = tuple(
        evaluate_relationship_head(predictor, control_layer, control_head, pairs)
        for control_layer, control_head in rng.sample(candidates, random_control_count)
    )
    return RelationshipBenchmarkReport(
        selected=selected,
        random_controls=controls,
        pair_count=len(pairs),
        seed=seed,
    )

