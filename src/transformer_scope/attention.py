"""Attention-pattern extraction and cross-prompt head profiling."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any

import torch

from .benchmark import BenchmarkCase
from .predictor import Predictor


@dataclass(frozen=True)
class AttentionSource:
    position: int
    token: str
    weight: float


@dataclass(frozen=True)
class AttentionReport:
    prompt: str
    layer: int
    head: int
    query_position: int
    query_token: str
    sources: tuple[AttentionSource, ...]
    entropy: float
    normalized_entropy: float
    peak_attention: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProfileCase:
    category: str
    split: str
    target: str
    attention: AttentionReport


@dataclass(frozen=True)
class HeadAttentionProfile:
    layer: int
    head: int
    cases: tuple[ProfileCase, ...]
    mean_peak_attention: float
    mean_normalized_entropy: float
    mean_self_attention: float
    mean_previous_token_attention: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def inspect_attention(
    predictor: Predictor,
    prompt: str,
    layer: int,
    head: int,
    query_position: int = -1,
) -> AttentionReport:
    """Return one head's causal attention distribution for a query token position."""
    predictor._validate_head(layer, head)
    if not prompt.strip():
        raise ValueError("Prompt must contain at least one non-whitespace character.")
    inputs = predictor.tokenizer(prompt, return_tensors="pt").to(predictor.device)
    token_ids = inputs["input_ids"][0].tolist()
    token_count = len(token_ids)
    resolved_query = query_position if query_position >= 0 else token_count + query_position
    if not 0 <= resolved_query < token_count:
        raise ValueError(
            f"Query position must resolve between 0 and {token_count - 1}; "
            f"received {query_position}."
        )

    with torch.inference_mode():
        outputs = predictor.model(**inputs, output_attentions=True)
    layer_attention = outputs.attentions[layer]
    if layer_attention is None:
        raise RuntimeError("The model did not return attention matrices; eager attention is required.")

    # Causal attention only includes source positions at or before the query.
    weights = layer_attention[0, head, resolved_query, : resolved_query + 1].float().cpu()
    weights = weights / weights.sum()
    decoded = [predictor.tokenizer.decode([token_id]) for token_id in token_ids]
    sources = tuple(
        AttentionSource(position=index, token=decoded[index], weight=float(weight))
        for index, weight in enumerate(weights.tolist())
    )
    entropy = -sum(source.weight * math.log(max(source.weight, 1e-45)) for source in sources)
    maximum_entropy = math.log(len(sources)) if len(sources) > 1 else 0.0
    normalized_entropy = entropy / maximum_entropy if maximum_entropy else 0.0
    return AttentionReport(
        prompt=prompt,
        layer=layer,
        head=head,
        query_position=resolved_query,
        query_token=decoded[resolved_query],
        sources=sources,
        entropy=entropy,
        normalized_entropy=normalized_entropy,
        peak_attention=max(source.weight for source in sources),
    )


def profile_attention_head(
    predictor: Predictor,
    layer: int,
    head: int,
    cases: tuple[BenchmarkCase, ...],
) -> HeadAttentionProfile:
    """Compare final-position attention from one head across a benchmark suite."""
    if not cases:
        raise ValueError("Attention profiling requires at least one case.")
    profiled: list[ProfileCase] = []
    self_weights: list[float] = []
    previous_weights: list[float] = []
    for case in cases:
        report = inspect_attention(predictor, case.prompt, layer, head, query_position=-1)
        profiled.append(ProfileCase(case.category, case.split, case.target, report))
        self_weights.append(report.sources[-1].weight)
        previous_weights.append(report.sources[-2].weight if len(report.sources) > 1 else 0.0)
    return HeadAttentionProfile(
        layer=layer,
        head=head,
        cases=tuple(profiled),
        mean_peak_attention=mean(case.attention.peak_attention for case in profiled),
        mean_normalized_entropy=mean(
            case.attention.normalized_entropy for case in profiled
        ),
        mean_self_attention=mean(self_weights),
        mean_previous_token_attention=mean(previous_weights),
    )

