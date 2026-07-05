"""Stage 2: schema-enforced structured output.

Mirrors course file 06-data-eng-with-llms/02-structured-output.py, which uses the
Outlines library to constrain a model to a JSON schema with a ``sentiment`` enum.
Here the JSON schema comes from the shared Pydantic model, so the constrained
generation and the downstream validation use one source of truth. Whatever the
backend returns is parsed into a validated ``ReviewSentiment`` object; an
unexpected label is rejected rather than silently accepted.

Run:

    python -m src.stage2_structured
    LLM_BACKEND=outlines python -m src.stage2_structured
"""

from __future__ import annotations

from typing import List

from pydantic import ValidationError

from .classifier import Classifier, get_classifier
from .schema import ReviewSentiment

_DEMO_REVIEWS: List[str] = [
    "This is absolutely delightful!",
    "This was the worst hotel I've ever seen.",
    "Great location but the rooms were dirty.",
]


def classify_structured(review: str, classifier: Classifier) -> ReviewSentiment:
    """Classify a review and validate the result against the schema.

    Args:
        review: Raw review text.
        classifier: A backend implementing ``Classifier``.

    Returns:
        A validated ``ReviewSentiment`` instance.

    Raises:
        ValidationError: If the backend returns a label outside the enum.
    """
    label = classifier.classify(review)
    return ReviewSentiment.model_validate({"sentiment": label})


def main() -> None:
    """Classify demo reviews into validated structured records."""
    classifier = get_classifier()
    print(f"Backend: {classifier.name}\n")
    for review in _DEMO_REVIEWS:
        try:
            record = classify_structured(review, classifier)
            print(f"{record.model_dump_json()}  <-  {review}")
        except ValidationError as exc:
            print(f"REJECTED ({exc.error_count()} errors)  <-  {review}")


if __name__ == "__main__":
    main()
