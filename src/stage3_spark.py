"""Stage 3 (flagship): LLM text classification at scale on PySpark.

Mirrors course file 06-data-eng-with-llms/03-spark-llms.py, which builds a Spark
DataFrame of reviews and applies a sentiment classifier through a UDF. The course
uses a plain ``@udf`` that initializes a GPU Mistral-7B model once per worker via
``functools.cache``. This version keeps that exact pattern, a UDF with a per-worker
lazy-loaded model, but swaps in the pluggable CPU backend so the whole job runs
locally, offline, with no Hugging Face token and no GPU.

Run:

    python -m src.stage3_spark
    python -m src.stage3_spark --input data/reviews.jsonl --output data/spark_out
    LLM_BACKEND=transformers python -m src.stage3_spark
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import udf
from pyspark.sql.types import StringType

from .classifier import get_classifier

_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_INPUT = _ROOT / "data" / "reviews.jsonl"

_FALLBACK_REVIEWS: List[Tuple[int, str]] = [
    (1, "This is absolutely delightful!"),
    (2, "This was the worst hotel I've ever seen."),
    (3, "Great location but the rooms were dirty."),
    (4, "Staff were friendly and helpful."),
    (5, "Mediocre breakfast, but I would stay again."),
]


@udf(StringType())
def sentiment_udf(review: str) -> str:
    """Classify one review inside a Spark worker, reusing a per-worker model.

    The classifier is built lazily and cached with ``functools.lru_cache`` so the
    (potentially heavy) model is constructed once per worker process and then
    reused for every row that worker handles. Defining the loader inside the UDF
    keeps the closure self-contained, which is what lets Spark ship it to
    executors cleanly. This mirrors the course's nested ``functools.cache``
    model loader and is the key to running an LLM classifier at scale.

    Args:
        review: A single review string from the DataFrame.

    Returns:
        The sentiment label as a string.
    """
    from functools import lru_cache

    from src.classifier import Classifier, get_classifier

    @lru_cache(maxsize=1)
    def _load() -> Classifier:
        return get_classifier()

    return _load().classify(str(review))


def build_spark(app_name: str = "ReviewsClassifier") -> SparkSession:
    """Create a local Spark session for the classification job.

    Args:
        app_name: Spark application name.

    Returns:
        A configured local ``SparkSession``.
    """
    # Pin driver and worker to this exact interpreter so Spark does not pick up a
    # different Python from the shell environment and fail on a version mismatch.
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    # Ensure a JVM is discoverable; fall back to the macOS java_home helper when
    # JAVA_HOME is not already exported (Spark needs a JDK on the PATH).
    if not os.environ.get("JAVA_HOME"):
        try:
            import subprocess

            detected = subprocess.run(
                ["/usr/libexec/java_home"], capture_output=True, text=True, check=False
            ).stdout.strip()
            if detected:
                os.environ["JAVA_HOME"] = detected
        except Exception:  # pragma: no cover - non-macOS or no helper present
            pass
    return (
        SparkSession.builder.appName(app_name)
        .master(os.environ.get("SPARK_MASTER", "local[*]"))
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def load_reviews_df(spark: SparkSession, input_path: Optional[Path]) -> DataFrame:
    """Load reviews into a Spark DataFrame with columns ``review_id`` and ``review``.

    Reads the JSONL dataset when present, otherwise falls back to a small inline
    set so the job always has data to process.

    Args:
        spark: Active Spark session.
        input_path: Optional path to a JSONL reviews file.

    Returns:
        A DataFrame with ``review_id`` and ``review`` columns.
    """
    if input_path and input_path.exists():
        raw = spark.read.json(str(input_path))
        return raw.select(
            raw["review_id"].cast("string").alias("review_id"),
            raw["text"].alias("review"),
        )
    return spark.createDataFrame(_FALLBACK_REVIEWS, ["review_id", "review"])


def run_spark_job(input_path: Optional[Path] = None, output_dir: Optional[Path] = None) -> List[dict]:
    """Run the end-to-end Spark classification job.

    Args:
        input_path: Optional JSONL input path.
        output_dir: Optional directory to write partitioned JSON results.

    Returns:
        The classified rows collected to the driver as a list of dicts.
    """
    spark = build_spark()
    try:
        df = load_reviews_df(spark, input_path)
        result_df = df.withColumn("sentiment", sentiment_udf(df["review"]))
        result_df.show(truncate=60)
        rows = [row.asDict() for row in result_df.collect()]
        if output_dir is not None:
            result_df.coalesce(1).write.mode("overwrite").json(str(output_dir))
        return rows
    finally:
        spark.stop()


def _summarize(rows: Iterator[dict]) -> None:
    """Print sentiment counts for the classified rows."""
    counts = {"positive": 0, "negative": 0}
    total = 0
    for row in rows:
        label = str(row.get("sentiment", ""))
        if label in counts:
            counts[label] += 1
        total += 1
    print(f"\nClassified {total} reviews at scale.")
    print(f"  positive: {counts['positive']}")
    print(f"  negative: {counts['negative']}")


def main() -> None:
    """Parse arguments and run the Spark classification job."""
    parser = argparse.ArgumentParser(description="Classify reviews at scale with PySpark.")
    parser.add_argument("--input", type=Path, default=_DEFAULT_INPUT, help="Input reviews JSONL.")
    parser.add_argument("--output", type=Path, default=None, help="Optional output directory.")
    args = parser.parse_args()

    classifier_name = get_classifier().name
    print(f"Backend: {classifier_name}\n")
    rows = run_spark_job(args.input, args.output)
    _summarize(iter(rows))


if __name__ == "__main__":
    main()
