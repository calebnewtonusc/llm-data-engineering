"""Stage 1: simple transformers inference.

Mirrors course file 06-data-eng-with-llms/01-simple-transformers.py, which loads
a text-generation model and prompts it to classify a review as positive or
negative. Here the same "classify a review" interface is served by a pluggable
backend so it runs on CPU with no Hugging Face token by default.

Run:

    python -m src.stage1_transformers
    LLM_BACKEND=transformers python -m src.stage1_transformers
"""

from __future__ import annotations

from typing import List

from .classifier import Classifier, get_classifier

_DEMO_REVIEWS: List[str] = [
    "This is absolutely delightful!",
    "This was the worst hotel I've ever seen.",
    "Staff were friendly and helpful.",
]


def classify_review(review: str, classifier: Classifier) -> str:
    """Classify a single review, matching the course function signature.

    Args:
        review: Raw review text.
        classifier: A backend implementing ``Classifier``.

    Returns:
        The sentiment label as a string.
    """
    return classifier.classify(review)


def main() -> None:
    """Classify a few demo reviews and print each result."""
    classifier = get_classifier()
    print(f"Backend: {classifier.name}\n")
    for review in _DEMO_REVIEWS:
        label = classify_review(review, classifier)
        print(f"[{label:<8}] {review}")


if __name__ == "__main__":
    main()
