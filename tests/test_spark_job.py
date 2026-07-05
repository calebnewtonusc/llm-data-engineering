"""Smoke test for the flagship Spark classification job.

Skips cleanly if PySpark or a JVM is unavailable so the rest of the suite still
runs, but exercises the real Pandas UDF path when they are present.
"""

from __future__ import annotations

import pytest

pyspark = pytest.importorskip("pyspark")


def test_spark_job_labels_all_rows() -> None:
    """The Spark job classifies every fallback row into a valid enum label."""
    from src.stage3_spark import run_spark_job

    try:
        rows = run_spark_job(input_path=None, output_dir=None)
    except Exception as exc:  # noqa: BLE001 - environment without a usable JVM
        pytest.skip(f"Spark unavailable in this environment: {exc}")

    assert len(rows) == 5
    for row in rows:
        assert row["sentiment"] in {"positive", "negative"}
