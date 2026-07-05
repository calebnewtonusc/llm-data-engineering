"""Evaluate classifier accuracy against hand-labeled reviews.

Reviews in ``data/reviews.jsonl`` carry a ``gold`` sentiment label. This module
scores the selected backend against those labels, which is how you would sanity
check a backend before running it across a large Spark job.

Run:

    python -m src.evaluate
    LLM_BACKEND=transformers python -m src.evaluate
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from .classifier import get_classifier

_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_INPUT = _ROOT / "data" / "reviews.jsonl"


def load_labeled(path: Path) -> List[Dict[str, object]]:
    """Load reviews that carry a gold sentiment label.

    Args:
        path: Path to the reviews JSONL file.

    Returns:
        Review dicts that include a string ``gold`` field.
    """
    labeled: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row.get("gold"), str):
                labeled.append(row)
    return labeled


def evaluate(path: Path = _DEFAULT_INPUT, backend_name: str | None = None) -> Dict[str, object]:
    """Score the selected backend on the labeled reviews.

    Args:
        path: Path to the reviews JSONL file.
        backend_name: Backend override; defaults to the environment selection.

    Returns:
        A report dict with accuracy, sample size, and per-example rows.
    """
    classifier = get_classifier(backend_name)
    labeled = load_labeled(path)
    hits = 0
    rows: List[Dict[str, object]] = []
    for review in labeled:
        predicted = classifier.classify(str(review["text"]))
        gold = str(review["gold"]).lower()
        correct = predicted == gold
        hits += int(correct)
        rows.append(
            {
                "review_id": review.get("review_id"),
                "predicted": predicted,
                "gold": gold,
                "correct": correct,
            }
        )
    sample = len(labeled)
    return {
        "backend": classifier.name,
        "sample_size": sample,
        "accuracy": round(hits / sample, 3) if sample else 0.0,
        "rows": rows,
    }


def main() -> None:
    """Run the evaluation and print a readable report."""
    report = evaluate()
    print(f"Backend:      {report['backend']}")
    print(f"Sample size:  {report['sample_size']}")
    print(f"Accuracy:     {report['accuracy']}\n")
    for row in report["rows"]:
        mark = "ok  " if row["correct"] else "MISS"
        print(f"  {row['review_id']:<8} [{mark}] predicted={row['predicted']:<8} gold={row['gold']}")


if __name__ == "__main__":
    main()
