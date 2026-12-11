"""Detector models for text detection baselines.

Most registered models are stubs -- untrained placeholders that exist to exercise
the evaluation pipeline -- and say so in their own docstrings. ``azure-batch`` is
not: it calls a real deployed detector.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .azure_batch import AzureBatchDetector
from .base import ModelOutput, ModelUnavailableError, TextDetector
from .cache import ScoreCache, ScoreCacheError, resolve_score_cache_path
from .length_heuristic import LengthHeuristicStubDetector
from .prompting_smol import SmolLMPromptingDetector
from .torch_linear import TorchLinearStubDetector

__all__ = [
    "AzureBatchDetector",
    "build_model",
    "get_default_model_names",
    "LengthHeuristicStubDetector",
    "list_registered_models",
    "MODEL_REGISTRY",
    "ModelOutput",
    "ModelSpec",
    "ModelUnavailableError",
    "register_model",
    "resolve_score_cache_path",
    "ScoreCache",
    "ScoreCacheError",
    "SmolLMPromptingDetector",
    "TextDetector",
    "TorchLinearStubDetector",
]


ModelFactory = Callable[[float, int], TextDetector]


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing one registered model factory."""

    name: str
    factory: ModelFactory
    is_default: bool


MODEL_REGISTRY: dict[str, ModelSpec] = {}


def _canon(name: str) -> str:
    return name.strip().lower()


def register_model(name: str, factory: ModelFactory, *, is_default: bool = True) -> None:
    """Register or replace a model factory."""
    key = _canon(name)
    MODEL_REGISTRY[key] = ModelSpec(name=key, factory=factory, is_default=is_default)


def list_registered_models() -> list[str]:
    """Return registered model names in registration order."""
    return list(MODEL_REGISTRY.keys())


def get_default_model_names() -> tuple[str, ...]:
    """Return default model names for CLI evaluation."""
    return tuple(spec.name for spec in MODEL_REGISTRY.values() if spec.is_default)


def build_model(model_name: str, ood_margin: float, seed: int) -> TextDetector:
    """Instantiate a registered model by name."""
    key = _canon(model_name)
    if key not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model '{model_name}'. Valid options: {valid}")
    return MODEL_REGISTRY[key].factory(ood_margin, seed)


def _torch_normalized_factory(ood_margin: float, seed: int) -> TextDetector:
    return TorchLinearStubDetector(model_name="dummy-norm", normalized_scores=True, ood_margin=ood_margin, seed=seed)


def _torch_raw_factory(ood_margin: float, seed: int) -> TextDetector:
    return TorchLinearStubDetector(model_name="dummy-raw", normalized_scores=False, ood_margin=ood_margin, seed=seed)


def _length_normalized_factory(ood_margin: float, seed: int) -> TextDetector:
    return LengthHeuristicStubDetector(
        model_name="length",
        normalized_scores=True,
        ood_margin=ood_margin,
        seed=seed,
    )


def _smollm2_prompting_factory(ood_margin: float, seed: int) -> TextDetector:
    return SmolLMPromptingDetector(
        model_name="smollm2",
        normalized_scores=True,
        ood_margin=ood_margin,
        seed=seed,
    )


def _azure_batch_factory(ood_margin: float, seed: int) -> TextDetector:
    return AzureBatchDetector(
        model_name="azure-batch",
        normalized_scores=False,
        ood_margin=ood_margin,
        seed=seed,
    )


register_model("dummy-norm", _torch_normalized_factory)
register_model("dummy-raw", _torch_raw_factory)
register_model("length", _length_normalized_factory)
register_model("smollm2", _smollm2_prompting_factory, is_default=False)
# Not a default: every evaluation costs a remote batch job, and the endpoint
# needs credentials that a fresh checkout does not have.
register_model("azure-batch", _azure_batch_factory, is_default=False)
