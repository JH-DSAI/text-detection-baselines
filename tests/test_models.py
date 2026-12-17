"""Tests for model implementations in text_detection_baselines.models."""

from __future__ import annotations

import numpy as np
import pytest

from text_detection_baselines.models import (
    MODEL_REGISTRY,
    build_model,
    get_default_model_names,
    list_registered_models,
    register_model,
)
from text_detection_baselines.models.base import ModelOutput
from text_detection_baselines.models.length_heuristic import LengthHeuristicStubDetector
from text_detection_baselines.models.prompting_smol import SmolLMPromptingDetector
from text_detection_baselines.models.torch_linear import TorchLinearStubDetector

_QUESTION = "Should children be taught to compete or to co-operate?"

_TEXTS = [
    "short",
    "a longer human-written text with varied vocabulary and diverse structure",
    "machine generated text with repeated repeated repeated repeated patterns",
]


def test_build_model_length_normalized():
    model = build_model("length", ood_margin=0.05, seed=1)
    assert isinstance(model, LengthHeuristicStubDetector)
    assert model.normalized_scores is True


def test_build_model_torch_normalized():
    model = build_model("dummy-norm", ood_margin=0.05, seed=1)
    assert isinstance(model, TorchLinearStubDetector)
    assert model.normalized_scores is True


def test_build_model_torch_raw():
    model = build_model("dummy-raw", ood_margin=0.05, seed=1)
    assert isinstance(model, TorchLinearStubDetector)
    assert model.normalized_scores is False


def test_build_model_invalid_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("not-a-model", ood_margin=0.05, seed=1)


def test_length_heuristic_output_shape():
    model = LengthHeuristicStubDetector("length", normalized_scores=True, ood_margin=0.05, seed=1)
    output = model.predict(_QUESTION, _TEXTS)
    assert isinstance(output, ModelOutput)
    assert output.scores.shape == (3,)
    assert output.predictions.shape == (3,)
    assert output.ood_flags.shape == (3,)


def test_length_heuristic_scores_normalized():
    model = LengthHeuristicStubDetector("length", normalized_scores=True, ood_margin=0.0, seed=1)
    output = model.predict(_QUESTION, _TEXTS)
    assert np.all(output.scores >= 0.0)
    assert np.all(output.scores <= 1.0)


def test_torch_raw_scores_unbounded():
    model = TorchLinearStubDetector("dummy-raw", normalized_scores=False, ood_margin=0.0, seed=1)
    output = model.predict(_QUESTION, _TEXTS)
    # Raw scores can be outside [0, 1]
    assert output.scores.shape == (3,)


def test_torch_normalized_scores_in_unit_interval():
    model = TorchLinearStubDetector("dummy-norm", normalized_scores=True, ood_margin=0.0, seed=1)
    output = model.predict(_QUESTION, _TEXTS)
    assert np.all(output.scores >= 0.0)
    assert np.all(output.scores <= 1.0)


def test_determinism_same_seed():
    model1 = build_model("dummy-norm", ood_margin=0.05, seed=42)
    model2 = build_model("dummy-norm", ood_margin=0.05, seed=42)
    out1 = model1.predict(_QUESTION, _TEXTS)
    out2 = model2.predict(_QUESTION, _TEXTS)
    np.testing.assert_array_equal(out1.scores, out2.scores)


def test_model_registry_defaults_present():
    names = list_registered_models()
    assert names == ["dummy-norm", "dummy-raw", "length", "smollm2", "azure-batch"]
    assert get_default_model_names() == ("dummy-norm", "dummy-raw", "length")


def test_register_model_runtime():
    def custom_factory(ood_margin: float, seed: int):
        return LengthHeuristicStubDetector("custom-length", normalized_scores=True, ood_margin=ood_margin, seed=seed)

    register_model("custom-length", custom_factory)
    try:
        model = build_model("custom-length", ood_margin=0.01, seed=2)
        assert isinstance(model, LengthHeuristicStubDetector)
        assert model.model_name == "custom-length"
    finally:
        MODEL_REGISTRY.pop("custom-length", None)


def test_build_prompting_model_from_registry():
    model = build_model("smollm2", ood_margin=0.05, seed=1)
    assert isinstance(model, SmolLMPromptingDetector)
    assert model.normalized_scores is True


def test_prompting_model_predict_shape_with_monkeypatch(monkeypatch):
    model = SmolLMPromptingDetector("smollm2", normalized_scores=True, ood_margin=0.1, seed=1)

    def fake_score_single(self, text: str) -> float:
        return 0.8 if "machine" in text else 0.2

    monkeypatch.setattr(SmolLMPromptingDetector, "_score_single", fake_score_single)
    output = model.predict(_QUESTION, _TEXTS)

    assert isinstance(output, ModelOutput)
    assert output.scores.shape == (3,)
    assert output.predictions.shape == (3,)
    assert output.ood_flags.shape == (3,)
    assert np.all(output.scores >= 0.0)
    assert np.all(output.scores <= 1.0)


@pytest.fixture
def scored_texts(monkeypatch):
    """Stand in for SmolLM2's forward passes, recording each text that is scored."""
    scored = []

    def fake_score_single(self, text: str) -> float:
        scored.append(text)
        return 0.8 if "machine" in text else 0.2

    monkeypatch.setattr(SmolLMPromptingDetector, "_score_single", fake_score_single)
    return scored


@pytest.fixture
def cached_smollm2(make_score_cache):
    """Build detectors, each reading a fresh handle on a cache file, as a separate run would."""

    def build(cache_path, ood_margin=0.1, **kwargs):
        model = SmolLMPromptingDetector("smollm2", normalized_scores=True, ood_margin=ood_margin, seed=1, **kwargs)
        model.score_cache = make_score_cache(cache_path)
        return model

    return build


def test_prompting_model_reads_its_scores_back_from_the_cache(cached_smollm2, scored_texts, tmp_path):
    expected = cached_smollm2(tmp_path / "scores.sqlite3").predict(_QUESTION, _TEXTS)
    scored_texts.clear()

    output = cached_smollm2(tmp_path / "scores.sqlite3").predict(_QUESTION, _TEXTS)

    assert scored_texts == []
    np.testing.assert_array_equal(output.scores, expected.scores)
    np.testing.assert_array_equal(output.ood_flags, expected.ood_flags)


def test_prompting_model_caches_each_answer_on_its_own(cached_smollm2, scored_texts, tmp_path):
    # The question is ignored, so a different question or subset of answers
    # still reuses the scores of the answers it shares.
    cached_smollm2(tmp_path / "scores.sqlite3").predict(_QUESTION, _TEXTS[:2])
    scored_texts.clear()

    cached_smollm2(tmp_path / "scores.sqlite3").predict("Another question entirely?", _TEXTS)

    assert scored_texts == [_TEXTS[2]]


def test_prompting_model_applies_a_new_ood_margin_to_cached_scores(cached_smollm2, scored_texts, tmp_path):
    cached_smollm2(tmp_path / "scores.sqlite3", ood_margin=0.0).predict(_QUESTION, _TEXTS)
    scored_texts.clear()

    output = cached_smollm2(tmp_path / "scores.sqlite3", ood_margin=0.4).predict(_QUESTION, _TEXTS)

    assert scored_texts == []
    # Every fake score is 0.2 or 0.8, a difference of 0.3 from 0.5, so inside the latter margin
    # supplied to the prompting model.
    assert output.ood_flags.all()


def test_prompting_model_rescores_under_another_revision(cached_smollm2, scored_texts, tmp_path):
    cached_smollm2(tmp_path / "scores.sqlite3", hf_revision="aaa").predict(_QUESTION, _TEXTS)
    scored_texts.clear()

    cached_smollm2(tmp_path / "scores.sqlite3", hf_revision="bbb").predict(_QUESTION, _TEXTS)

    assert scored_texts == _TEXTS
