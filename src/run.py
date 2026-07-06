"""Run all three course stages end to end.

    python -m src.run

Runs stage 1 (simple transformers inference), stage 2 (schema-enforced
structured output), and stage 3 (LLM classification at scale on Spark) in
sequence with the selected backend. Defaults to a real Hugging Face transformer
(distilbert SST-2) on CPU; set LLM_BACKEND=offline for the network-free
keyword fallback.
"""

from __future__ import annotations

from . import stage1_transformers, stage2_structured, stage3_spark


def main() -> None:
    """Execute all three stages with clear section headers."""
    print("=" * 70)
    print("STAGE 1: simple transformers inference")
    print("=" * 70)
    stage1_transformers.main()

    print("\n" + "=" * 70)
    print("STAGE 2: schema-enforced structured output")
    print("=" * 70)
    stage2_structured.main()

    print("\n" + "=" * 70)
    print("STAGE 3: LLM classification at scale on Spark")
    print("=" * 70)
    stage3_spark.main()


if __name__ == "__main__":
    main()
