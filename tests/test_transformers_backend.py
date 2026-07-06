"""Smoke tests for the real Hugging Face transformer backend (the default).

These tests exercise the genuine distilbert SST-2 model when the transformer
stack and the model are available. They skip cleanly (rather than fail) when
transformers/torch are missing or the model cannot be fetched, so CI without a
network or the heavy dependencies stays green while a machine that has the model
verifies the real LLM path end to end.
"""

from __future__ import annotations

import pytest

transformers = pytest.importorskip("transformers")
pytest.importorskip("torch")

from src.classifier import TransformersClassifier, get_classifier  # noqa: E402
from src.schema import Sentiment  # noqa: E402


def _try_load() -> TransformersClassifier:
    """Load the real transformer classifier or skip if it cannot be fetched."""
    try:
        return TransformersClassifier()
    except Exception as exc:  # noqa: BLE001 - offline machine or missing weights
        pytest.skip(f"Transformer model unavailable in this environment: {exc}")


def test_default_backend_is_transformers() -> None:
    """With no env override the factory selects the real transformer backend."""
    import os

    if os.environ.get("LLM_BACKEND", "transformers").lower() != "transformers":
        pytest.skip("LLM_BACKEND is overridden in this environment")
    classifier = _try_load()
    assert classifier.name == "transformers"
    assert get_classifier("transformers").name == "transformers"


def test_real_model_directional_sentiment() -> None:
    """The genuine transformer separates clear positive from clear negative text."""
    classifier = _try_load()
    valid = {s.value for s in Sentiment}

    positive = classifier.classify("These headphones are amazing, best purchase all year.")
    negative = classifier.classify("Terrible build quality, it broke and I want a refund.")

    assert positive in valid and negative in valid
    assert positive == Sentiment.POSITIVE.value
    assert negative == Sentiment.NEGATIVE.value
