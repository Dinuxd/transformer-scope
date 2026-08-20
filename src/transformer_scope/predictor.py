"""GPT-style next-token prediction and residual-stream inspection."""

from __future__ import annotations

import os

# Transformers may otherwise import an unrelated, broken TensorFlow installation.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .device import describe_device, resolve_device


DEFAULT_CALIBRATION_PROMPTS = (
    "The quick brown fox jumps over the lazy dog.",
    "Scientists study the natural world using experiments.",
    "Music can evoke memories and strong emotions.",
    "A computer executes instructions stored in memory.",
    "The weather changed unexpectedly during the afternoon.",
    "She opened the book and began reading the first chapter.",
    "Many cities have parks, libraries, and public transport.",
    "Learning a new skill requires time and deliberate practice.",
)


@dataclass(frozen=True)
class Prediction:
    token_id: int
    token: str
    probability: float
    logit: float


@dataclass(frozen=True)
class LayerPrediction:
    layer: int
    predictions: tuple[Prediction, ...]


@dataclass(frozen=True)
class PredictionReport:
    prompt: str
    input_tokens: tuple[str, ...]
    model: str
    device: str
    predictions: tuple[Prediction, ...]
    layers: tuple[LayerPrediction, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HeadAblationReport:
    """Before/after measurements for intervening on one attention head's output."""

    baseline: PredictionReport
    layer: int
    head: int
    mode: str
    target: Prediction
    ablated_target: Prediction
    ablated_predictions: tuple[Prediction, ...]

    @property
    def probability_delta(self) -> float:
        return self.ablated_target.probability - self.target.probability

    @property
    def logit_delta(self) -> float:
        return self.ablated_target.logit - self.target.logit

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["probability_delta"] = self.probability_delta
        data["logit_delta"] = self.logit_delta
        data["intervention"] = f"{self.mode}_head_output"
        return data


@dataclass(frozen=True)
class MLPAblationReport:
    """Before/after measurements for replacing one transformer's MLP output."""

    baseline: PredictionReport
    layer: int
    mode: str
    target: Prediction
    ablated_target: Prediction
    ablated_predictions: tuple[Prediction, ...]

    @property
    def probability_delta(self) -> float:
        return self.ablated_target.probability - self.target.probability

    @property
    def logit_delta(self) -> float:
        return self.ablated_target.logit - self.target.logit

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["probability_delta"] = self.probability_delta
        data["logit_delta"] = self.logit_delta
        data["intervention"] = f"{self.mode}_mlp_output"
        return data


class Predictor:
    """Load a local causal language model and inspect its next-token prediction."""

    def __init__(self, model_path: str | Path, device: str = "auto") -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model directory does not exist: {self.model_path}")

        self.device = resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            local_files_only=True,
            # Eager attention exposes attention matrices for the inspection API.
            # GPT-2 logits remain equivalent to the optimized SDPA implementation.
            attn_implementation="eager",
        ).to(self.device)
        self.model.eval()
        self._calibration_cache: dict[tuple[str, ...], tuple[torch.Tensor, ...]] = {}
        self._mlp_calibration_cache: dict[tuple[str, ...], tuple[torch.Tensor, ...]] = {}
        self._baseline_logits_cache: dict[str, torch.Tensor] = {}

    def predict(self, prompt: str, top_k: int = 10, include_layers: bool = False) -> PredictionReport:
        """Return final predictions and, optionally, a logit-lens trace."""
        top_k = self._validate_prompt_and_top_k(prompt, top_k)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs, output_hidden_states=include_layers)

        final_predictions = self._top_predictions(outputs.logits[0, -1], top_k)
        layers: tuple[LayerPrediction, ...] = ()
        if include_layers:
            layers = self._layer_predictions(outputs.hidden_states, top_k)

        token_ids = inputs["input_ids"][0].tolist()
        # Decode each token for human-readable, Windows-console-safe text. GPT-2's
        # tokenizer-native strings contain markers such as "Ġ" for leading spaces.
        input_tokens = tuple(self.tokenizer.decode([token_id]) for token_id in token_ids)
        return PredictionReport(
            prompt=prompt,
            input_tokens=input_tokens,
            model=self.model_path.name,
            device=describe_device(self.device),
            predictions=final_predictions,
            layers=layers,
        )

    def ablate_head(
        self,
        prompt: str,
        layer: int,
        head: int,
        target_token: str | None = None,
        top_k: int = 10,
        mode: str = "zero",
        calibration_prompts: tuple[str, ...] | None = None,
    ) -> HeadAblationReport:
        """Replace one head's output before the attention output projection.

        Layer and head indices are zero-based. The intervention is applied at every
        sequence position for the selected head during one forward pass. ``mode='mean'``
        uses a global per-layer activation mean estimated from calibration prompts.
        """
        self._validate_head(layer, head)
        top_k = self._validate_prompt_and_top_k(prompt, top_k)
        if mode not in {"zero", "mean"}:
            raise ValueError("Ablation mode must be either 'zero' or 'mean'.")
        baseline_logits = self._baseline_logits(prompt)
        token_ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"][0].tolist()
        baseline = PredictionReport(
            prompt=prompt,
            input_tokens=tuple(self.tokenizer.decode([token_id]) for token_id in token_ids),
            model=self.model_path.name,
            device=describe_device(self.device),
            predictions=self._top_predictions(baseline_logits, top_k),
        )

        if target_token is None:
            target_id = baseline.predictions[0].token_id
        else:
            target_ids = self.tokenizer.encode(target_token, add_special_tokens=False)
            if len(target_ids) != 1:
                raise ValueError(
                    f"Target {target_token!r} maps to {len(target_ids)} tokens; "
                    "head-ablation scoring currently requires exactly one token."
                )
            target_id = target_ids[0]

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        projection = self.model.transformer.h[layer].attn.c_proj
        head_dimension = int(self.model.config.n_embd) // int(self.model.config.n_head)
        start = head * head_dimension
        stop = start + head_dimension

        replacement: torch.Tensor | None = None
        if mode == "mean":
            prompts = calibration_prompts or DEFAULT_CALIBRATION_PROMPTS
            if not prompts:
                raise ValueError("Mean ablation requires at least one calibration prompt.")
            replacement = self._calibrate_head_means(tuple(prompts))[layer][start:stop]

        def replace_selected_head(
            _module: torch.nn.Module,
            args: tuple[torch.Tensor, ...],
        ) -> tuple[torch.Tensor, ...]:
            concatenated_heads = args[0]
            modified = concatenated_heads.clone()
            if replacement is None:
                modified[..., start:stop] = 0
            else:
                modified[..., start:stop] = replacement.to(
                    device=modified.device,
                    dtype=modified.dtype,
                )
            return (modified, *args[1:])

        handle = projection.register_forward_pre_hook(replace_selected_head)
        try:
            with torch.inference_mode():
                ablated_logits = self.model(**inputs).logits[0, -1]
        finally:
            # Hooks must never leak into later baseline runs, even if inference fails.
            handle.remove()

        baseline_target = self._prediction_for_token_from_logits(baseline_logits, target_id)
        ablated_target = self._prediction_for_token_from_logits(ablated_logits, target_id)
        return HeadAblationReport(
            baseline=baseline,
            layer=layer,
            head=head,
            mode=mode,
            target=baseline_target,
            ablated_target=ablated_target,
            ablated_predictions=self._top_predictions(ablated_logits, top_k),
        )

    def _validate_prompt_and_top_k(self, prompt: str, top_k: int) -> int:
        if not prompt.strip():
            raise ValueError("Prompt must contain at least one non-whitespace character.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        return min(top_k, int(self.model.config.vocab_size))

    def _baseline_logits(self, prompt: str) -> torch.Tensor:
        """Return cached CPU logits for deterministic, non-intervened inference."""
        if prompt not in self._baseline_logits_cache:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                logits = self.model(**inputs).logits[0, -1]
            self._baseline_logits_cache[prompt] = logits.detach().float().cpu()
        return self._baseline_logits_cache[prompt]

    def _calibrate_head_means(self, prompts: tuple[str, ...]) -> tuple[torch.Tensor, ...]:
        """Estimate global mean concatenated-head outputs for every layer."""
        if prompts in self._calibration_cache:
            return self._calibration_cache[prompts]

        layer_count = int(self.model.config.n_layer)
        hidden_size = int(self.model.config.n_embd)
        sums = [torch.zeros(hidden_size, dtype=torch.float64) for _ in range(layer_count)]
        counts = [0 for _ in range(layer_count)]
        handles: list[torch.utils.hooks.RemovableHandle] = []

        def make_capture(layer: int):
            def capture(
                _module: torch.nn.Module,
                args: tuple[torch.Tensor, ...],
            ) -> None:
                values = args[0].detach().to(device="cpu", dtype=torch.float64)
                sums[layer].add_(values.sum(dim=(0, 1)))
                counts[layer] += values.shape[0] * values.shape[1]

            return capture

        for layer, block in enumerate(self.model.transformer.h):
            handles.append(block.attn.c_proj.register_forward_pre_hook(make_capture(layer)))

        try:
            with torch.inference_mode():
                for prompt in prompts:
                    if not prompt.strip():
                        continue
                    inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
                    self.model(**inputs)
        finally:
            for handle in handles:
                handle.remove()

        if any(count == 0 for count in counts):
            raise ValueError("Calibration prompts contained no usable tokens.")
        means = tuple((sums[layer] / counts[layer]).float() for layer in range(layer_count))
        self._calibration_cache[prompts] = means
        return means

    def ablate_mlp(
        self,
        prompt: str,
        layer: int,
        target_token: str | None = None,
        top_k: int = 10,
        mode: str = "mean",
        calibration_prompts: tuple[str, ...] | None = None,
    ) -> MLPAblationReport:
        """Replace an entire block MLP output with zero or a calibrated mean vector."""
        layer_count = int(self.model.config.n_layer)
        if not 0 <= layer < layer_count:
            raise ValueError(f"Layer must be between 0 and {layer_count - 1}; received {layer}.")
        top_k = self._validate_prompt_and_top_k(prompt, top_k)
        if mode not in {"zero", "mean"}:
            raise ValueError("Ablation mode must be either 'zero' or 'mean'.")

        baseline_logits = self._baseline_logits(prompt)
        token_ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"][0].tolist()
        baseline = PredictionReport(
            prompt=prompt,
            input_tokens=tuple(self.tokenizer.decode([token_id]) for token_id in token_ids),
            model=self.model_path.name,
            device=describe_device(self.device),
            predictions=self._top_predictions(baseline_logits, top_k),
        )
        if target_token is None:
            target_id = baseline.predictions[0].token_id
        else:
            target_ids = self.tokenizer.encode(target_token, add_special_tokens=False)
            if len(target_ids) != 1:
                raise ValueError(
                    f"Target {target_token!r} maps to {len(target_ids)} tokens; "
                    "MLP-ablation scoring requires exactly one token."
                )
            target_id = target_ids[0]

        replacement: torch.Tensor | None = None
        if mode == "mean":
            prompts = calibration_prompts or DEFAULT_CALIBRATION_PROMPTS
            replacement = self._calibrate_mlp_means(tuple(prompts))[layer]

        mlp = self.model.transformer.h[layer].mlp

        def replace_mlp_output(
            _module: torch.nn.Module,
            _args: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> torch.Tensor:
            if replacement is None:
                return torch.zeros_like(output)
            return replacement.to(device=output.device, dtype=output.dtype).expand_as(output)

        handle = mlp.register_forward_hook(replace_mlp_output)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        try:
            with torch.inference_mode():
                ablated_logits = self.model(**inputs).logits[0, -1]
        finally:
            handle.remove()

        return MLPAblationReport(
            baseline=baseline,
            layer=layer,
            mode=mode,
            target=self._prediction_for_token_from_logits(baseline_logits, target_id),
            ablated_target=self._prediction_for_token_from_logits(ablated_logits, target_id),
            ablated_predictions=self._top_predictions(ablated_logits, top_k),
        )

    def _calibrate_mlp_means(self, prompts: tuple[str, ...]) -> tuple[torch.Tensor, ...]:
        """Estimate a global post-MLP output mean for every transformer block."""
        if prompts in self._mlp_calibration_cache:
            return self._mlp_calibration_cache[prompts]
        if not prompts or not any(prompt.strip() for prompt in prompts):
            raise ValueError("MLP mean ablation requires at least one calibration prompt.")

        layer_count = int(self.model.config.n_layer)
        hidden_size = int(self.model.config.n_embd)
        sums = [torch.zeros(hidden_size, dtype=torch.float64) for _ in range(layer_count)]
        counts = [0 for _ in range(layer_count)]
        handles: list[torch.utils.hooks.RemovableHandle] = []

        def make_capture(layer_index: int):
            def capture(
                _module: torch.nn.Module,
                _args: tuple[torch.Tensor, ...],
                output: torch.Tensor,
            ) -> None:
                values = output.detach().to(device="cpu", dtype=torch.float64)
                sums[layer_index].add_(values.sum(dim=(0, 1)))
                counts[layer_index] += values.shape[0] * values.shape[1]

            return capture

        for layer_index, block in enumerate(self.model.transformer.h):
            handles.append(block.mlp.register_forward_hook(make_capture(layer_index)))
        try:
            with torch.inference_mode():
                for calibration_prompt in prompts:
                    if calibration_prompt.strip():
                        inputs = self.tokenizer(calibration_prompt, return_tensors="pt").to(self.device)
                        self.model(**inputs)
        finally:
            for handle in handles:
                handle.remove()

        if any(count == 0 for count in counts):
            raise ValueError("Calibration prompts contained no usable tokens.")
        means = tuple((sums[index] / counts[index]).float() for index in range(layer_count))
        self._mlp_calibration_cache[prompts] = means
        return means

    def _validate_head(self, layer: int, head: int) -> None:
        layer_count = int(self.model.config.n_layer)
        head_count = int(self.model.config.n_head)
        if not 0 <= layer < layer_count:
            raise ValueError(f"Layer must be between 0 and {layer_count - 1}; received {layer}.")
        if not 0 <= head < head_count:
            raise ValueError(f"Head must be between 0 and {head_count - 1}; received {head}.")

    def _prediction_for_token(self, prompt: str, token_id: int) -> Prediction:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1]
        return self._prediction_for_token_from_logits(logits, token_id)

    def _prediction_for_token_from_logits(
        self,
        logits: torch.Tensor,
        token_id: int,
    ) -> Prediction:
        probabilities = torch.softmax(logits.float(), dim=-1)
        return Prediction(
            token_id=token_id,
            token=self.tokenizer.decode([token_id]),
            probability=float(probabilities[token_id].item()),
            logit=float(logits[token_id].item()),
        )

    def _layer_predictions(
        self,
        hidden_states: tuple[torch.Tensor, ...],
        top_k: int,
    ) -> tuple[LayerPrediction, ...]:
        """Apply GPT-2's final layer norm and unembedding to each residual stream."""
        if not hasattr(self.model, "transformer") or not hasattr(self.model.transformer, "ln_f"):
            raise NotImplementedError("Layer tracing currently supports GPT-2-style models only.")

        traced: list[LayerPrediction] = []
        with torch.inference_mode():
            final_index = len(hidden_states) - 1
            for layer, state in enumerate(hidden_states):
                # Hugging Face returns pre-block embeddings, each block output,
                # and a final state that has already passed through ln_f.
                normalized = (
                    state[:, -1, :]
                    if layer == final_index
                    else self.model.transformer.ln_f(state[:, -1, :])
                )
                logits = self.model.lm_head(normalized)[0]
                traced.append(LayerPrediction(layer, self._top_predictions(logits, top_k)))
        return tuple(traced)

    def _top_predictions(self, logits: torch.Tensor, top_k: int) -> tuple[Prediction, ...]:
        probabilities = torch.softmax(logits.float(), dim=-1)
        values, token_ids = torch.topk(probabilities, top_k)
        predictions: list[Prediction] = []
        for probability, token_id in zip(values.tolist(), token_ids.tolist(), strict=True):
            predictions.append(
                Prediction(
                    token_id=token_id,
                    token=self.tokenizer.decode([token_id]),
                    probability=probability,
                    logit=float(logits[token_id].item()),
                )
            )
        return tuple(predictions)
