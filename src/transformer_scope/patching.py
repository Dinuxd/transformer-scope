"""Cross-prompt activation patching for individual attention-head outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as functional

from .predictor import Prediction, Predictor


@dataclass(frozen=True)
class TokenEffect:
    token_id: int
    token: str
    baseline_probability: float
    patched_probability: float
    probability_delta: float
    baseline_logit: float
    patched_logit: float
    logit_delta: float


@dataclass(frozen=True)
class ActivationPatchReport:
    source_prompt: str
    target_prompt: str
    layer: int
    head: int
    source_position: int
    target_position: int
    source_query_token: str
    target_query_token: str
    source_answer_effect: TokenEffect
    target_answer_effect: TokenEffect
    baseline_predictions: tuple[Prediction, ...]
    patched_predictions: tuple[Prediction, ...]
    kl_patched_from_baseline: float
    source_activation_norm: float
    target_activation_norm: float
    activation_cosine_similarity: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _single_token_id(predictor: Predictor, token: str, label: str) -> int:
    token_ids = predictor.tokenizer.encode(token, add_special_tokens=False)
    if len(token_ids) != 1:
        raise ValueError(
            f"{label} {token!r} maps to {len(token_ids)} tokens; "
            "activation-patch scoring requires exactly one token."
        )
    return token_ids[0]


def _resolve_position(position: int, token_count: int, label: str) -> int:
    resolved = position if position >= 0 else token_count + position
    if not 0 <= resolved < token_count:
        raise ValueError(
            f"{label} position must resolve between 0 and {token_count - 1}; "
            f"received {position}."
        )
    return resolved


def _token_effect(
    predictor: Predictor,
    baseline_logits: torch.Tensor,
    patched_logits: torch.Tensor,
    token_id: int,
) -> TokenEffect:
    baseline = predictor._prediction_for_token_from_logits(baseline_logits, token_id)
    patched = predictor._prediction_for_token_from_logits(patched_logits, token_id)
    return TokenEffect(
        token_id=token_id,
        token=baseline.token,
        baseline_probability=baseline.probability,
        patched_probability=patched.probability,
        probability_delta=patched.probability - baseline.probability,
        baseline_logit=baseline.logit,
        patched_logit=patched.logit,
        logit_delta=patched.logit - baseline.logit,
    )


def patch_head_output(
    predictor: Predictor,
    source_prompt: str,
    target_prompt: str,
    layer: int,
    head: int,
    source_answer_token: str | None = None,
    target_answer_token: str | None = None,
    source_position: int = -1,
    target_position: int = -1,
    top_k: int = 5,
) -> ActivationPatchReport:
    """Patch one source head vector into one target position and continue inference."""
    predictor._validate_head(layer, head)
    top_k = predictor._validate_prompt_and_top_k(target_prompt, top_k)
    predictor._validate_prompt_and_top_k(source_prompt, 1)

    source_inputs = predictor.tokenizer(source_prompt, return_tensors="pt").to(predictor.device)
    target_inputs = predictor.tokenizer(target_prompt, return_tensors="pt").to(predictor.device)
    source_ids = source_inputs["input_ids"][0].tolist()
    target_ids = target_inputs["input_ids"][0].tolist()
    resolved_source = _resolve_position(source_position, len(source_ids), "Source")
    resolved_target = _resolve_position(target_position, len(target_ids), "Target")

    baseline_source_logits = predictor._baseline_logits(source_prompt)
    baseline_target_logits = predictor._baseline_logits(target_prompt)
    if source_answer_token is None:
        source_answer_id = int(torch.argmax(baseline_source_logits).item())
    else:
        source_answer_id = _single_token_id(
            predictor, source_answer_token, "Source answer token"
        )
    if target_answer_token is None:
        target_answer_id = int(torch.argmax(baseline_target_logits).item())
    else:
        target_answer_id = _single_token_id(
            predictor, target_answer_token, "Target answer token"
        )

    projection = predictor.model.transformer.h[layer].attn.c_proj
    head_dimension = int(predictor.model.config.n_embd) // int(predictor.model.config.n_head)
    start = head * head_dimension
    stop = start + head_dimension
    captured_source: list[torch.Tensor] = []

    def capture_source(
        _module: torch.nn.Module,
        args: tuple[torch.Tensor, ...],
    ) -> None:
        captured_source.append(args[0][0, resolved_source, start:stop].detach().clone())

    capture_handle = projection.register_forward_pre_hook(capture_source)
    try:
        with torch.inference_mode():
            predictor.model(**source_inputs)
    finally:
        capture_handle.remove()
    if len(captured_source) != 1:
        raise RuntimeError("Expected exactly one source head activation to be captured.")
    source_activation = captured_source[0]

    captured_target: list[torch.Tensor] = []

    def patch_target(
        _module: torch.nn.Module,
        args: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, ...]:
        values = args[0]
        captured_target.append(values[0, resolved_target, start:stop].detach().clone())
        modified = values.clone()
        modified[0, resolved_target, start:stop] = source_activation.to(
            device=modified.device,
            dtype=modified.dtype,
        )
        return (modified, *args[1:])

    patch_handle = projection.register_forward_pre_hook(patch_target)
    try:
        with torch.inference_mode():
            patched_logits = predictor.model(**target_inputs).logits[0, -1]
    finally:
        patch_handle.remove()
    if len(captured_target) != 1:
        raise RuntimeError("Expected exactly one target head activation to be captured.")
    target_activation = captured_target[0]

    baseline_probabilities = torch.softmax(baseline_target_logits.float(), dim=-1)
    patched_probabilities = torch.softmax(patched_logits.float(), dim=-1).cpu()
    kl_divergence = torch.sum(
        patched_probabilities
        * (
            torch.log(patched_probabilities.clamp_min(1e-45))
            - torch.log(baseline_probabilities.clamp_min(1e-45))
        )
    )
    cosine = functional.cosine_similarity(
        source_activation.float(),
        target_activation.float(),
        dim=0,
    )
    return ActivationPatchReport(
        source_prompt=source_prompt,
        target_prompt=target_prompt,
        layer=layer,
        head=head,
        source_position=resolved_source,
        target_position=resolved_target,
        source_query_token=predictor.tokenizer.decode([source_ids[resolved_source]]),
        target_query_token=predictor.tokenizer.decode([target_ids[resolved_target]]),
        source_answer_effect=_token_effect(
            predictor,
            baseline_target_logits,
            patched_logits,
            source_answer_id,
        ),
        target_answer_effect=_token_effect(
            predictor,
            baseline_target_logits,
            patched_logits,
            target_answer_id,
        ),
        baseline_predictions=predictor._top_predictions(baseline_target_logits, top_k),
        patched_predictions=predictor._top_predictions(patched_logits, top_k),
        kl_patched_from_baseline=float(kl_divergence.item()),
        source_activation_norm=float(torch.linalg.vector_norm(source_activation.float()).item()),
        target_activation_norm=float(torch.linalg.vector_norm(target_activation.float()).item()),
        activation_cosine_similarity=float(cosine.item()),
    )

