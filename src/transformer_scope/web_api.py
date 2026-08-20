"""Framework-free application service used by the local TransformerScope dashboard."""

from __future__ import annotations

import threading
from typing import Any

import torch

from . import __version__
from .advanced import (
    build_analysis_report,
    causal_trace,
    compare_prompts,
    generate_with_trace,
    inspect_neuron,
    layer_token_map,
    scan_neuron_candidates,
)
from .attention import inspect_attention
from .device import describe_device
from .predictor import Predictor
from .prompt_scan import scan_prompt_heads


class APIError(ValueError):
    """A user-facing request validation error."""


class DashboardAPI:
    """Validate dashboard requests and serialize calls to the shared model."""

    def __init__(self, predictor: Predictor) -> None:
        self.predictor = predictor
        self._model_lock = threading.Lock()

    def status(self) -> dict[str, Any]:
        status = {
            "app_version": __version__,
            "api_schema": 3,
            "model": self.predictor.model_path.name,
            "device": str(self.predictor.device),
            "device_description": describe_device(self.predictor.device),
            "layers": int(self.predictor.model.config.n_layer),
            "heads": int(self.predictor.model.config.n_head),
            "parameters": sum(parameter.numel() for parameter in self.predictor.model.parameters()),
            "max_positions": int(getattr(self.predictor.model.config, "n_positions", 1024)),
            "neuron_count": int(
                getattr(self.predictor.model.config, "n_inner", None)
                or 4 * int(self.predictor.model.config.n_embd)
            ),
        }
        if self.predictor.device.type == "cuda":
            status["cuda_allocated_bytes"] = int(torch.cuda.memory_allocated(self.predictor.device))
            status["cuda_reserved_bytes"] = int(torch.cuda.memory_reserved(self.predictor.device))
        return status

    def handle(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if path == "/api/predict":
            return self._predict(payload)
        if path == "/api/attention":
            return self._attention(payload)
        if path == "/api/ablate":
            return self._ablate(payload)
        if path == "/api/head-scan":
            return self._head_scan(payload)
        if path == "/api/generate":
            return self._generate(payload)
        if path == "/api/layer-map":
            return self._layer_map(payload)
        if path == "/api/neuron":
            return self._neuron(payload)
        if path == "/api/neuron-scan":
            return self._neuron_scan(payload)
        if path == "/api/compare":
            return self._compare(payload)
        if path == "/api/causal-trace":
            return self._causal_trace(payload)
        if path == "/api/analysis-report":
            return self._analysis_report(payload)
        raise APIError(f"Unknown API endpoint: {path}")

    def _prompt(self, payload: dict[str, Any], name: str = "prompt") -> str:
        prompt = payload.get(name)
        if not isinstance(prompt, str) or not prompt.strip():
            raise APIError(f"{name} must be a non-empty string")
        if len(prompt) > 2_000:
            raise APIError(f"{name} must contain at most 2,000 characters")
        token_count = len(self.predictor.tokenizer.encode(prompt, add_special_tokens=False))
        maximum = min(int(getattr(self.predictor.model.config, "n_positions", 1024)), 256)
        if token_count > maximum:
            raise APIError(f"{name} contains {token_count} tokens; dashboard analyses allow at most {maximum}")
        return prompt

    @staticmethod
    def _integer(
        payload: dict[str, Any],
        name: str,
        default: int,
        minimum: int,
        maximum: int,
    ) -> int:
        value = payload.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int):
            raise APIError(f"{name} must be an integer")
        if not minimum <= value <= maximum:
            raise APIError(f"{name} must be between {minimum} and {maximum}")
        return value

    def _predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = self._prompt(payload)
        top_k = self._integer(payload, "top_k", 5, 1, 20)
        include_layers = payload.get("include_layers", True)
        if not isinstance(include_layers, bool):
            raise APIError("include_layers must be a boolean")
        with self._model_lock:
            return self.predictor.predict(prompt, top_k, include_layers).to_dict()

    def _attention(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = self._prompt(payload)
        layer = self._integer(
            payload,
            "layer",
            0,
            0,
            int(self.predictor.model.config.n_layer) - 1,
        )
        head = self._integer(
            payload,
            "head",
            0,
            0,
            int(self.predictor.model.config.n_head) - 1,
        )
        query_position = payload.get("query_position", -1)
        if isinstance(query_position, bool) or not isinstance(query_position, int):
            raise APIError("query_position must be an integer")
        with self._model_lock:
            return inspect_attention(
                self.predictor,
                prompt,
                layer,
                head,
                query_position,
            ).to_dict()

    def _ablate(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = self._prompt(payload)
        layer = self._integer(
            payload,
            "layer",
            0,
            0,
            int(self.predictor.model.config.n_layer) - 1,
        )
        head = self._integer(
            payload,
            "head",
            0,
            0,
            int(self.predictor.model.config.n_head) - 1,
        )
        top_k = self._integer(payload, "top_k", 5, 1, 20)
        mode = payload.get("mode", "mean")
        if mode not in {"zero", "mean"}:
            raise APIError("mode must be either 'zero' or 'mean'")
        target = payload.get("target")
        if target is not None and not isinstance(target, str):
            raise APIError("target must be a string or null")
        with self._model_lock:
            return self.predictor.ablate_head(
                prompt,
                layer,
                head,
                target_token=target or None,
                top_k=top_k,
                mode=mode,
            ).to_dict()

    def _head_scan(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = self._prompt(payload)
        mode = payload.get("mode", "mean")
        if mode not in {"zero", "mean"}:
            raise APIError("mode must be either 'zero' or 'mean'")
        target = payload.get("target")
        if target is not None and not isinstance(target, str):
            raise APIError("target must be a string or null")
        with self._model_lock:
            return scan_prompt_heads(
                self.predictor,
                prompt,
                target_token=target or None,
                mode=mode,
            ).to_dict()

    def _generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = self._prompt(payload)
        max_new_tokens = self._integer(payload, "max_new_tokens", 12, 1, 64)
        top_k = self._integer(payload, "top_k", 5, 1, 10)
        with self._model_lock:
            return generate_with_trace(self.predictor, prompt, max_new_tokens, top_k).to_dict()

    def _layer_map(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = self._prompt(payload)
        target = payload.get("target")
        if target is not None and not isinstance(target, str):
            raise APIError("target must be a string or null")
        with self._model_lock:
            return layer_token_map(self.predictor, prompt, target or None).to_dict()

    def _neuron(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = self._prompt(payload)
        layer = self._integer(payload, "layer", 0, 0, int(self.predictor.model.config.n_layer) - 1)
        neuron_maximum = int(
            getattr(self.predictor.model.config, "n_inner", None)
            or 4 * int(self.predictor.model.config.n_embd)
        ) - 1
        neuron = self._integer(payload, "neuron", 0, 0, neuron_maximum)
        target = payload.get("target")
        if target is not None and not isinstance(target, str):
            raise APIError("target must be a string or null")
        with self._model_lock:
            return inspect_neuron(self.predictor, prompt, layer, neuron, target or None).to_dict()

    def _neuron_scan(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = self._prompt(payload)
        layer = self._integer(payload, "layer", 0, 0, int(self.predictor.model.config.n_layer) - 1)
        candidate_count = self._integer(payload, "candidate_count", 16, 1, 64)
        target = payload.get("target")
        if target is not None and not isinstance(target, str):
            raise APIError("target must be a string or null")
        with self._model_lock:
            return scan_neuron_candidates(
                self.predictor, prompt, layer, target or None, candidate_count
            ).to_dict()

    def _compare(self, payload: dict[str, Any]) -> dict[str, Any]:
        first_prompt = self._prompt(payload, "first_prompt")
        second_prompt = self._prompt(payload, "second_prompt")
        target = payload.get("target")
        if target is not None and not isinstance(target, str):
            raise APIError("target must be a string or null")
        with self._model_lock:
            return compare_prompts(
                self.predictor, first_prompt, second_prompt, target or None
            ).to_dict()

    def _causal_trace(self, payload: dict[str, Any]) -> dict[str, Any]:
        clean_prompt = self._prompt(payload, "clean_prompt")
        corrupted_prompt = self._prompt(payload, "corrupted_prompt")
        target = payload.get("target")
        if not isinstance(target, str) or not target:
            raise APIError("target must be a non-empty string")
        token_position = self._integer(payload, "token_position", -1, -256, 255)
        with self._model_lock:
            return causal_trace(
                self.predictor, clean_prompt, corrupted_prompt, target, token_position
            ).to_dict()

    def _analysis_report(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = self._prompt(payload)
        target = payload.get("target")
        if target is not None and not isinstance(target, str):
            raise APIError("target must be a string or null")
        mode = payload.get("mode", "mean")
        if mode not in {"zero", "mean"}:
            raise APIError("mode must be either 'zero' or 'mean'")
        with self._model_lock:
            return build_analysis_report(self.predictor, prompt, target or None, mode).to_dict()
