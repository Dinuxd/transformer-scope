"""Higher-level GPT-2 analyses used by the CLI and local dashboard."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as functional

from .predictor import LayerPrediction, Prediction, Predictor
from .prompt_scan import scan_prompt_heads


@dataclass(frozen=True)
class GenerationStep:
    step: int
    context_token_count: int
    selected: Prediction
    predictions: tuple[Prediction, ...]
    layers: tuple[LayerPrediction, ...]


@dataclass(frozen=True)
class GenerationScanReport:
    prompt: str
    generated_text: str
    full_text: str
    steps: tuple[GenerationStep, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LayerTokenCell:
    layer: int
    position: int
    input_token: str
    top_token: str
    top_probability: float
    entropy: float
    normalized_entropy: float
    activation_norm: float
    target_probability: float | None
    target_rank: int | None


@dataclass(frozen=True)
class LayerTokenMapReport:
    prompt: str
    tokens: tuple[str, ...]
    target_token: str | None
    layer_count: int
    cells: tuple[LayerTokenCell, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NeuronTokenActivation:
    position: int
    token: str
    activation: float


@dataclass(frozen=True)
class NeuronCandidate:
    neuron: int
    activation: float
    probability_delta: float
    logit_delta: float


@dataclass(frozen=True)
class NeuronReport:
    prompt: str
    layer: int
    neuron: int
    neuron_count: int
    target: Prediction
    ablated_target: Prediction
    probability_delta: float
    logit_delta: float
    activations: tuple[NeuronTokenActivation, ...]
    ablated_predictions: tuple[Prediction, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NeuronScanReport:
    prompt: str
    layer: int
    target_token: str
    candidate_count: int
    candidates: tuple[NeuronCandidate, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PromptLayerComparison:
    layer: int
    cosine_similarity: float
    first_target_probability: float
    second_target_probability: float
    probability_delta: float


@dataclass(frozen=True)
class PromptComparisonReport:
    first_prompt: str
    second_prompt: str
    target_token: str
    first_tokens: tuple[str, ...]
    second_tokens: tuple[str, ...]
    layers: tuple[PromptLayerComparison, ...]
    first_prediction: Prediction
    second_prediction: Prediction

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CausalTracePoint:
    layer: int
    patched_probability: float
    patched_logit: float
    log_probability_recovery: float


@dataclass(frozen=True)
class CausalTraceReport:
    clean_prompt: str
    corrupted_prompt: str
    target_token: str
    token_position: int
    clean_probability: float
    corrupted_probability: float
    points: tuple[CausalTracePoint, ...]
    strongest_layer: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnalysisReport:
    prompt: str
    target_token: str
    target_probability: float
    target_rank: int
    emergence_layer: int | None
    strongest_head: str
    strongest_head_probability_delta: float
    strongest_mlp_layer: int
    strongest_mlp_probability_delta: float
    layer_target_probabilities: tuple[float, ...]
    findings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _single_token_id(predictor: Predictor, token: str, label: str = "Target") -> int:
    token_ids = predictor.tokenizer.encode(token, add_special_tokens=False)
    if len(token_ids) != 1:
        raise ValueError(f"{label} {token!r} maps to {len(token_ids)} tokens; exactly one is required.")
    return int(token_ids[0])


def _layer_logits(predictor: Predictor, state: torch.Tensor, layer: int, final: int) -> torch.Tensor:
    normalized = state if layer == final else predictor.model.transformer.ln_f(state)
    return predictor.model.lm_head(normalized)


def generate_with_trace(
    predictor: Predictor,
    prompt: str,
    max_new_tokens: int = 12,
    top_k: int = 5,
) -> GenerationScanReport:
    """Greedily generate text and retain a logit-lens trace for every new token."""
    top_k = predictor._validate_prompt_and_top_k(prompt, top_k)
    if not 1 <= max_new_tokens <= 64:
        raise ValueError("max_new_tokens must be between 1 and 64.")
    encoded = predictor.tokenizer(prompt, return_tensors="pt")["input_ids"].to(predictor.device)
    maximum_positions = int(getattr(predictor.model.config, "n_positions", 1024))
    if encoded.shape[1] + max_new_tokens > maximum_positions:
        raise ValueError(f"Prompt plus generation must fit within {maximum_positions} GPT-2 positions.")

    generated_ids: list[int] = []
    steps: list[GenerationStep] = []
    for step_index in range(max_new_tokens):
        with torch.inference_mode():
            outputs = predictor.model(input_ids=encoded, output_hidden_states=True)
        logits = outputs.logits[0, -1]
        predictions = predictor._top_predictions(logits, top_k)
        selected = predictions[0]
        steps.append(
            GenerationStep(
                step=step_index + 1,
                context_token_count=int(encoded.shape[1]),
                selected=selected,
                predictions=predictions,
                layers=predictor._layer_predictions(outputs.hidden_states, min(top_k, 3)),
            )
        )
        generated_ids.append(selected.token_id)
        next_id = torch.tensor([[selected.token_id]], device=predictor.device)
        encoded = torch.cat((encoded, next_id), dim=1)
        if predictor.tokenizer.eos_token_id == selected.token_id:
            break

    generated_text = predictor.tokenizer.decode(generated_ids)
    return GenerationScanReport(prompt, generated_text, prompt + generated_text, tuple(steps))


def layer_token_map(
    predictor: Predictor,
    prompt: str,
    target_token: str | None = None,
) -> LayerTokenMapReport:
    """Project every token position at every residual-stream layer into vocabulary space."""
    predictor._validate_prompt_and_top_k(prompt, 1)
    inputs = predictor.tokenizer(prompt, return_tensors="pt").to(predictor.device)
    if inputs["input_ids"].shape[1] > 128:
        raise ValueError("Layer-token maps are limited to 128 input tokens.")
    target_id = _single_token_id(predictor, target_token) if target_token else None
    with torch.inference_mode():
        outputs = predictor.model(**inputs, output_hidden_states=True)
    tokens = tuple(predictor.tokenizer.decode([value]) for value in inputs["input_ids"][0].tolist())
    cells: list[LayerTokenCell] = []
    final_layer = len(outputs.hidden_states) - 1
    vocabulary_size = int(predictor.model.config.vocab_size)
    for layer, states in enumerate(outputs.hidden_states):
        with torch.inference_mode():
            logits = _layer_logits(predictor, states[0], layer, final_layer).float()
            probabilities = torch.softmax(logits, dim=-1)
            top_probabilities, top_ids = probabilities.max(dim=-1)
            entropies = -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum(dim=-1)
        for position, input_token in enumerate(tokens):
            target_probability = None
            target_rank = None
            if target_id is not None:
                target_probability = float(probabilities[position, target_id].item())
                target_rank = int((logits[position] > logits[position, target_id]).sum().item()) + 1
            cells.append(
                LayerTokenCell(
                    layer=layer,
                    position=position,
                    input_token=input_token,
                    top_token=predictor.tokenizer.decode([int(top_ids[position].item())]),
                    top_probability=float(top_probabilities[position].item()),
                    entropy=float(entropies[position].item()),
                    normalized_entropy=float(entropies[position].item() / math.log(vocabulary_size)),
                    activation_norm=float(states[0, position].float().norm().item()),
                    target_probability=target_probability,
                    target_rank=target_rank,
                )
            )
    return LayerTokenMapReport(prompt, tokens, target_token, len(outputs.hidden_states), tuple(cells))


def _capture_neuron_activations(predictor: Predictor, prompt: str, layer: int) -> tuple[torch.Tensor, Any]:
    predictor._validate_head(layer, 0)
    captured: list[torch.Tensor] = []

    def capture(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        captured.append(args[0].detach())

    projection = predictor.model.transformer.h[layer].mlp.c_proj
    handle = projection.register_forward_pre_hook(capture)
    inputs = predictor.tokenizer(prompt, return_tensors="pt").to(predictor.device)
    try:
        with torch.inference_mode():
            outputs = predictor.model(**inputs)
    finally:
        handle.remove()
    return captured[0], outputs


def inspect_neuron(
    predictor: Predictor,
    prompt: str,
    layer: int,
    neuron: int,
    target_token: str | None = None,
    top_k: int = 5,
) -> NeuronReport:
    """Inspect and causally zero one post-activation GPT-2 MLP neuron."""
    top_k = predictor._validate_prompt_and_top_k(prompt, top_k)
    activations, baseline_outputs = _capture_neuron_activations(predictor, prompt, layer)
    neuron_count = int(activations.shape[-1])
    if not 0 <= neuron < neuron_count:
        raise ValueError(f"Neuron must be between 0 and {neuron_count - 1}; received {neuron}.")
    baseline_logits = baseline_outputs.logits[0, -1]
    target_id = (
        _single_token_id(predictor, target_token)
        if target_token
        else int(torch.argmax(baseline_logits).item())
    )

    def zero_neuron(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        modified = args[0].clone()
        modified[..., neuron] = 0
        return (modified, *args[1:])

    projection = predictor.model.transformer.h[layer].mlp.c_proj
    handle = projection.register_forward_pre_hook(zero_neuron)
    inputs = predictor.tokenizer(prompt, return_tensors="pt").to(predictor.device)
    try:
        with torch.inference_mode():
            ablated_logits = predictor.model(**inputs).logits[0, -1]
    finally:
        handle.remove()

    tokens = tuple(predictor.tokenizer.decode([value]) for value in inputs["input_ids"][0].tolist())
    baseline_target = predictor._prediction_for_token_from_logits(baseline_logits, target_id)
    ablated_target = predictor._prediction_for_token_from_logits(ablated_logits, target_id)
    token_activations = tuple(
        NeuronTokenActivation(position, token, float(activations[0, position, neuron].item()))
        for position, token in enumerate(tokens)
    )
    return NeuronReport(
        prompt=prompt,
        layer=layer,
        neuron=neuron,
        neuron_count=neuron_count,
        target=baseline_target,
        ablated_target=ablated_target,
        probability_delta=ablated_target.probability - baseline_target.probability,
        logit_delta=ablated_target.logit - baseline_target.logit,
        activations=token_activations,
        ablated_predictions=predictor._top_predictions(ablated_logits, top_k),
    )


def scan_neuron_candidates(
    predictor: Predictor,
    prompt: str,
    layer: int,
    target_token: str | None = None,
    candidate_count: int = 16,
) -> NeuronScanReport:
    """Causally test the most active final-position neurons, avoiding a 3,072-forward scan."""
    if not 1 <= candidate_count <= 64:
        raise ValueError("candidate_count must be between 1 and 64.")
    activations, baseline_outputs = _capture_neuron_activations(predictor, prompt, layer)
    final_activations = activations[0, -1]
    candidate_count = min(candidate_count, int(final_activations.numel()))
    candidate_ids = torch.topk(final_activations.abs(), candidate_count).indices.tolist()
    baseline_logits = baseline_outputs.logits[0, -1]
    target_id = (
        _single_token_id(predictor, target_token)
        if target_token
        else int(torch.argmax(baseline_logits).item())
    )
    baseline_target = predictor._prediction_for_token_from_logits(baseline_logits, target_id)
    inputs = predictor.tokenizer(prompt, return_tensors="pt").to(predictor.device)
    candidates: list[NeuronCandidate] = []
    projection = predictor.model.transformer.h[layer].mlp.c_proj
    for neuron in candidate_ids:
        def zero_neuron(
            _module: torch.nn.Module,
            args: tuple[torch.Tensor, ...],
            selected: int = neuron,
        ) -> tuple[torch.Tensor, ...]:
            modified = args[0].clone()
            modified[..., selected] = 0
            return (modified, *args[1:])

        handle = projection.register_forward_pre_hook(zero_neuron)
        try:
            with torch.inference_mode():
                logits = predictor.model(**inputs).logits[0, -1]
        finally:
            handle.remove()
        changed = predictor._prediction_for_token_from_logits(logits, target_id)
        candidates.append(
            NeuronCandidate(
                neuron=int(neuron),
                activation=float(final_activations[neuron].item()),
                probability_delta=changed.probability - baseline_target.probability,
                logit_delta=changed.logit - baseline_target.logit,
            )
        )
    candidates.sort(key=lambda value: abs(value.logit_delta), reverse=True)
    return NeuronScanReport(
        prompt,
        layer,
        baseline_target.token,
        candidate_count,
        tuple(candidates),
    )


def compare_prompts(
    predictor: Predictor,
    first_prompt: str,
    second_prompt: str,
    target_token: str | None = None,
) -> PromptComparisonReport:
    """Compare final-query residual states and one target's trajectory across prompts."""
    predictor._validate_prompt_and_top_k(first_prompt, 1)
    predictor._validate_prompt_and_top_k(second_prompt, 1)
    first_inputs = predictor.tokenizer(first_prompt, return_tensors="pt").to(predictor.device)
    second_inputs = predictor.tokenizer(second_prompt, return_tensors="pt").to(predictor.device)
    with torch.inference_mode():
        first = predictor.model(**first_inputs, output_hidden_states=True)
        second = predictor.model(**second_inputs, output_hidden_states=True)
    target_id = (
        _single_token_id(predictor, target_token)
        if target_token
        else int(torch.argmax(first.logits[0, -1]).item())
    )
    target = predictor.tokenizer.decode([target_id])
    comparisons: list[PromptLayerComparison] = []
    final_layer = len(first.hidden_states) - 1
    for layer, (first_state, second_state) in enumerate(zip(first.hidden_states, second.hidden_states, strict=True)):
        first_vector = first_state[0, -1].float()
        second_vector = second_state[0, -1].float()
        cosine = float(functional.cosine_similarity(first_vector, second_vector, dim=0).item())
        with torch.inference_mode():
            first_logits = _layer_logits(predictor, first_state[:, -1], layer, final_layer)[0]
            second_logits = _layer_logits(predictor, second_state[:, -1], layer, final_layer)[0]
            first_probability = float(torch.softmax(first_logits.float(), dim=-1)[target_id].item())
            second_probability = float(torch.softmax(second_logits.float(), dim=-1)[target_id].item())
        comparisons.append(
            PromptLayerComparison(
                layer,
                cosine,
                first_probability,
                second_probability,
                second_probability - first_probability,
            )
        )
    first_prediction = predictor._prediction_for_token_from_logits(first.logits[0, -1], target_id)
    second_prediction = predictor._prediction_for_token_from_logits(second.logits[0, -1], target_id)
    first_tokens = tuple(predictor.tokenizer.decode([value]) for value in first_inputs["input_ids"][0].tolist())
    second_tokens = tuple(predictor.tokenizer.decode([value]) for value in second_inputs["input_ids"][0].tolist())
    return PromptComparisonReport(
        first_prompt,
        second_prompt,
        target,
        first_tokens,
        second_tokens,
        tuple(comparisons),
        first_prediction,
        second_prediction,
    )


def causal_trace(
    predictor: Predictor,
    clean_prompt: str,
    corrupted_prompt: str,
    target_token: str,
    token_position: int = -1,
) -> CausalTraceReport:
    """Restore one clean residual state into a corrupted run, one layer at a time."""
    target_id = _single_token_id(predictor, target_token)
    clean_inputs = predictor.tokenizer(clean_prompt, return_tensors="pt").to(predictor.device)
    corrupt_inputs = predictor.tokenizer(corrupted_prompt, return_tensors="pt").to(predictor.device)
    clean_length = int(clean_inputs["input_ids"].shape[1])
    corrupt_length = int(corrupt_inputs["input_ids"].shape[1])
    if clean_length != corrupt_length:
        raise ValueError("Causal tracing currently requires clean and corrupted prompts with equal token counts.")
    position = token_position if token_position >= 0 else clean_length + token_position
    if not 0 <= position < clean_length:
        raise ValueError(f"token_position must resolve between 0 and {clean_length - 1}.")
    clean_states: list[torch.Tensor | None] = [None] * int(predictor.model.config.n_layer)
    capture_handles: list[torch.utils.hooks.RemovableHandle] = []

    def make_capture(layer_index: int):
        def capture(
            _module: torch.nn.Module,
            _args: tuple[torch.Tensor, ...],
            output: tuple[torch.Tensor, ...],
        ) -> None:
            clean_states[layer_index] = output[0].detach()

        return capture

    for layer_index, block in enumerate(predictor.model.transformer.h):
        capture_handles.append(block.register_forward_hook(make_capture(layer_index)))
    try:
        with torch.inference_mode():
            clean = predictor.model(**clean_inputs)
    finally:
        for handle in capture_handles:
            handle.remove()
    with torch.inference_mode():
        corrupted = predictor.model(**corrupt_inputs)
    clean_target = predictor._prediction_for_token_from_logits(clean.logits[0, -1], target_id)
    corrupted_target = predictor._prediction_for_token_from_logits(corrupted.logits[0, -1], target_id)
    clean_log_probability = math.log(max(clean_target.probability, 1e-45))
    corrupted_log_probability = math.log(max(corrupted_target.probability, 1e-45))
    denominator = clean_log_probability - corrupted_log_probability
    points: list[CausalTracePoint] = []
    for layer, block in enumerate(predictor.model.transformer.h):
        captured_state = clean_states[layer]
        if captured_state is None:  # pragma: no cover - defensive hook boundary
            raise RuntimeError(f"Failed to capture clean residual state for layer {layer}.")
        clean_state = captured_state[0, position]

        def restore(
            _module: torch.nn.Module,
            _args: tuple[torch.Tensor, ...],
            output: tuple[torch.Tensor, ...],
        ) -> tuple[torch.Tensor, ...]:
            modified = output[0].clone()
            modified[0, position] = clean_state.to(modified)
            return (modified, *output[1:])

        handle = block.register_forward_hook(restore)
        try:
            with torch.inference_mode():
                patched_logits = predictor.model(**corrupt_inputs).logits[0, -1]
        finally:
            handle.remove()
        patched = predictor._prediction_for_token_from_logits(patched_logits, target_id)
        patched_log_probability = math.log(max(patched.probability, 1e-45))
        recovery = (
            0.0
            if abs(denominator) < 1e-12
            else (patched_log_probability - corrupted_log_probability) / denominator
        )
        points.append(CausalTracePoint(layer, patched.probability, patched.logit, recovery))
    strongest = max(points, key=lambda point: point.log_probability_recovery)
    return CausalTraceReport(
        clean_prompt,
        corrupted_prompt,
        target_token,
        position,
        clean_target.probability,
        corrupted_target.probability,
        tuple(points),
        strongest.layer,
    )


def build_analysis_report(
    predictor: Predictor,
    prompt: str,
    target_token: str | None = None,
    mode: str = "mean",
) -> AnalysisReport:
    """Run a bounded standard analysis and summarize measured results conservatively."""
    prediction = predictor.predict(prompt, top_k=10, include_layers=True)
    target_id = (
        _single_token_id(predictor, target_token)
        if target_token
        else prediction.predictions[0].token_id
    )
    target = predictor._prediction_for_token_from_logits(predictor._baseline_logits(prompt), target_id)
    baseline_logits = predictor._baseline_logits(prompt)
    target_rank = int((baseline_logits > baseline_logits[target_id]).sum().item()) + 1

    inputs = predictor.tokenizer(prompt, return_tensors="pt").to(predictor.device)
    with torch.inference_mode():
        outputs = predictor.model(**inputs, output_hidden_states=True)
    final_layer = len(outputs.hidden_states) - 1
    trajectory: list[float] = []
    emergence_layer: int | None = None
    for layer, state in enumerate(outputs.hidden_states):
        with torch.inference_mode():
            logits = _layer_logits(predictor, state[:, -1], layer, final_layer)[0]
            probability = float(torch.softmax(logits.float(), dim=-1)[target_id].item())
        trajectory.append(probability)
        rank = int((logits > logits[target_id]).sum().item()) + 1
        if emergence_layer is None and rank <= 10:
            emergence_layer = layer

    head_scan = scan_prompt_heads(predictor, prompt, target.token, mode=mode)
    strongest_head = min(head_scan.effects, key=lambda effect: effect.probability_delta)
    mlp_effects = tuple(
        predictor.ablate_mlp(prompt, layer, target.token, top_k=1, mode=mode)
        for layer in range(int(predictor.model.config.n_layer))
    )
    strongest_mlp = min(mlp_effects, key=lambda effect: effect.probability_delta)
    findings = [
        f"The model assigns {target.probability:.2%} probability and rank {target_rank} to {target.token!r}.",
        (
            f"The target first reaches the top 10 at residual layer {emergence_layer}."
            if emergence_layer is not None
            else "The target does not enter the top 10 at any residual layer."
        ),
        f"The largest suppressive head intervention is L{strongest_head.layer}H{strongest_head.head} "
        f"({strongest_head.probability_delta * 100:+.3f} percentage points).",
        f"The largest suppressive MLP intervention is layer {strongest_mlp.layer} "
        f"({strongest_mlp.probability_delta * 100:+.3f} percentage points).",
        "These are prompt-level causal measurements, so I use them for inspection rather than naming a component.",
    ]
    return AnalysisReport(
        prompt,
        target.token,
        target.probability,
        target_rank,
        emergence_layer,
        f"L{strongest_head.layer}H{strongest_head.head}",
        strongest_head.probability_delta,
        strongest_mlp.layer,
        strongest_mlp.probability_delta,
        tuple(trajectory),
        tuple(findings),
    )
