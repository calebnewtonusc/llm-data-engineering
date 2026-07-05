"""Typed schema for structured LLM output.

The ZTM course (06-data-eng-with-llms/02-structured-output.py) constrains model
output to a JSON schema with a single ``sentiment`` enum using the Outlines
library. This module keeps that exact contract and adds a Pydantic model so the
same schema drives both Outlines-style constrained generation and downstream
validation. Constraining generation to a schema is the core teaching point: the
model can only emit values the pipeline is prepared to accept.
"""

from __future__ import annotations

import json
from enum import Enum

from pydantic import BaseModel


class Sentiment(str, Enum):
    """Allowed sentiment labels, matching the course enum."""

    POSITIVE = "positive"
    NEGATIVE = "negative"


class ReviewSentiment(BaseModel):
    """Structured sentiment classification of a single review."""

    sentiment: Sentiment


def sentiment_json_schema() -> str:
    """Return the JSON Schema string handed to a constrained generator.

    This mirrors the hand-written schema in the course file but derives it from
    the Pydantic model so the two can never drift apart.

    Returns:
        A JSON Schema document as a string, ready for ``outlines.generate.json``.
    """
    return json.dumps(ReviewSentiment.model_json_schema())
