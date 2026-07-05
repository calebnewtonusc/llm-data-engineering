"""Tests that the offline backend runs with no deps and produces valid records."""

from __future__ import annotations

from pathlib import Path

from src.classifier import OfflineRuleClassifier, get_classifier
from src.evaluate import evaluate
from src.schema import ReviewSentiment, Sentiment
from src.stage1_transformers import classify_review
from src.stage2_structured import classify_structured

_DATA = Path(__file__).resolve().parent.parent / "data" / "reviews.jsonl"


def test_get_classifier_defaults_to_offline() -> None:
    """With no env set, the factory returns the offline backend."""
    assert get_classifier().name == "offline"


def test_offline_labels_are_in_enum() -> None:
    """Every offline label is a valid member of the sentiment enum."""
    classifier = OfflineRuleClassifier()
    valid = {s.value for s in Sentiment}
    for text in ["I love this, it is amazing", "This is terrible and broke", "the box"]:
        assert classifier.classify(text) in valid


def test_offline_directional_sentiment() -> None:
    """Clear positive and negative texts classify as expected."""
    classifier = OfflineRuleClassifier()
    assert classifier.classify("This is absolutely delightful and wonderful") == "positive"
    assert classifier.classify("This was the worst, awful and terrible") == "negative"


def test_stage1_and_stage2_produce_validated_records() -> None:
    """Stage 1 returns a label and stage 2 returns a validated model."""
    classifier = OfflineRuleClassifier()
    label = classify_review("Great product, highly recommend", classifier)
    assert label in {"positive", "negative"}

    record = classify_structured("Great product, highly recommend", classifier)
    assert isinstance(record, ReviewSentiment)
    assert record.sentiment.value == label


def test_offline_evaluation_beats_chance() -> None:
    """The offline backend clears a reasonable accuracy bar on labeled data."""
    report = evaluate(_DATA, backend_name="offline")
    assert report["sample_size"] >= 40
    assert report["accuracy"] >= 0.8
