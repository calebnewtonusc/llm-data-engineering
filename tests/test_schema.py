"""Schema validation tests: the structured-output contract must hold."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from src.schema import ReviewSentiment, Sentiment, sentiment_json_schema


def test_valid_sentiments_accepted() -> None:
    """Both enum values validate into a record."""
    for label in ("positive", "negative"):
        record = ReviewSentiment.model_validate({"sentiment": label})
        assert record.sentiment.value == label


def test_invalid_sentiment_rejected() -> None:
    """A label outside the enum is rejected, not silently coerced."""
    with pytest.raises(ValidationError):
        ReviewSentiment.model_validate({"sentiment": "meh"})


def test_missing_sentiment_rejected() -> None:
    """A record missing the required field is rejected."""
    with pytest.raises(ValidationError):
        ReviewSentiment.model_validate({})


def test_json_schema_is_valid_json_with_enum() -> None:
    """The exported JSON schema is parseable and carries the enum values."""
    schema = json.loads(sentiment_json_schema())
    assert "properties" in schema
    assert set(Sentiment.__members__.values()) == {Sentiment.POSITIVE, Sentiment.NEGATIVE}
    schema_text = json.dumps(schema)
    assert "positive" in schema_text and "negative" in schema_text
