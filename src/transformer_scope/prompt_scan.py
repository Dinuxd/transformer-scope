"""Single-prompt causal effect scans across attention heads."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch

from .predictor import Predictor


@dataclass(frozen=True)
class PromptHeadEffect:
    layer: int
    head: int
    baseline_probability: float
    intervened_probability: float
    probability_delta: float
    logit_delta: float


@dataclass(frozen=True)
class PromptHeadScanReport:
    prompt: str
    target_token: str
    target_token_id: int
    mode: str
    layer_count: int
    head_count: int
    effects: tuple[PromptHeadEffect, ...]
    strongest_negative: PromptHeadEffect
    strongest_positive: PromptHeadEffect
    maximum_absolute_effect: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def scan_prompt_heads(
    predictor: Predictor,
    prompt: str,
    target_token: str | None = None,
    mode: str = "mean",
    candidate_heads: tuple[tuple[int, int], ...] | None = None,
) -> PromptHeadScanReport:
    """Intervene on each requested head and measure one next-token probability."""
    predictor._validate_prompt_and_top_k(prompt, 1)
    if mode not in {"zero", "mean"}:
        raise ValueError("Scan mode must be either 'zero' or 'mean'.")
    baseline_logits = predictor._baseline_logits(prompt)
    if target_token is None:
        target_id = int(torch.argmax(baseline_logits).item())
        resolved_target = predictor.tokenizer.decode([target_id])
    else:
        target_ids = predictor.tokenizer.encode(target_token, add_special_tokens=False)
        if len(target_ids) != 1:
            raise ValueError(
                f"Target {target_token!r} maps to {len(target_ids)} tokens; "
                "head scanning requires exactly one token."
            )
        target_id = target_ids[0]
        resolved_target = target_token

    layer_count = int(predictor.model.config.n_layer)
    head_count = int(predictor.model.config.n_head)
    if candidate_heads is None:
        candidate_heads = tuple(
            (layer, head)
            for layer in range(layer_count)
            for head in range(head_count)
        )
    if not candidate_heads:
        raise ValueError("At least one candidate head is required.")

    effects: list[PromptHeadEffect] = []
    for layer, head in candidate_heads:
        predictor._validate_head(layer, head)
        experiment = predictor.ablate_head(
            prompt,
            layer,
            head,
            target_token=resolved_target,
            top_k=1,
            mode=mode,
        )
        effects.append(
            PromptHeadEffect(
                layer=layer,
                head=head,
                baseline_probability=experiment.target.probability,
                intervened_probability=experiment.ablated_target.probability,
                probability_delta=experiment.probability_delta,
                logit_delta=experiment.logit_delta,
            )
        )
    strongest_negative = min(effects, key=lambda effect: effect.probability_delta)
    strongest_positive = max(effects, key=lambda effect: effect.probability_delta)
    maximum = max(abs(effect.probability_delta) for effect in effects)
    return PromptHeadScanReport(
        prompt=prompt,
        target_token=resolved_target,
        target_token_id=target_id,
        mode=mode,
        layer_count=layer_count,
        head_count=head_count,
        effects=tuple(effects),
        strongest_negative=strongest_negative,
        strongest_positive=strongest_positive,
        maximum_absolute_effect=maximum,
    )

