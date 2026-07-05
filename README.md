# LLM Data Engineering

Three data engineering patterns for working with large language models, built to
mirror the ZTM Data Engineering course section on LLMs
(`06-data-eng-with-llms`) and refactored so the whole thing runs offline on a
laptop with no GPU and no API key.

1. Simple transformers inference: classify a review with a text model.
2. Schema-enforced structured output: constrain the model to a JSON schema with
   Outlines and validate the result with Pydantic.
3. The flagship: run the LLM classifier at scale across a Spark DataFrame using a
   UDF that loads its model once per worker.

The course versions run Mistral-7B on a CUDA GPU inside Databricks and require a
Hugging Face token. That is the right tool in production, but it cannot run in
CI or a portfolio review. This project keeps the same interface and the same
teaching points while making every stage runnable with a single command and no
secrets, by putting a pluggable backend behind the classifier.

## Architecture

```mermaid
flowchart LR
    A[Unstructured review text] --> B{Pluggable classifier backend}
    B -->|default| C[Offline rule engine]
    B -->|optional| D[Local transformers CPU]
    B -->|optional| E[Outlines schema-constrained]
    B -->|optional| F[OpenAI or Anthropic API]
    C --> G[JSON schema constrained output]
    D --> G
    E --> G
    F --> G
    G --> H[Pydantic validation]
    H --> I[Spark UDF applied at scale]
    I --> J[Structured labeled DataFrame]
```

Every backend returns a label from the same two-class enum. The label is
validated against a Pydantic model whose JSON schema is the exact schema handed
to the Outlines generator, so constrained generation and validation share one
source of truth.

## Backends

Select a backend with the `LLM_BACKEND` environment variable. The default is
`offline` so nothing needs to be installed or configured beyond the core
requirements.

| Backend       | `LLM_BACKEND`  | Requirements                     | Notes                                              |
| ------------- | -------------- | -------------------------------- | -------------------------------------------------- |
| Offline rules | `offline`      | none beyond core                 | Deterministic keyword scoring. The default.        |
| Local model   | `transformers` | `transformers`, `torch`          | Small distilbert SST-2 sentiment model on CPU.     |
| Outlines      | `outlines`     | `outlines`, `torch`              | Schema-constrained generation, mirrors the course. |
| OpenAI        | `openai`       | `openai`, `OPENAI_API_KEY`       | Key read from the environment, never hardcoded.    |
| Anthropic     | `anthropic`    | `anthropic`, `ANTHROPIC_API_KEY` | Key read from the environment, never hardcoded.    |

## Tech stack

- Python 3.11
- Pydantic 2 for the schema and validation
- PySpark 3.5 for distributed classification
- Outlines for schema-constrained generation (optional backend)
- Hugging Face transformers for local CPU inference (optional backend)
- pytest for the test suite

## How to run (offline, the default)

No API key and no model download are needed.

```bash
pip install -r requirements.txt

# Run all three stages end to end
python -m src.run

# Or run a single stage
python -m src.stage1_transformers
python -m src.stage2_structured
python -m src.stage3_spark

# Score the classifier against the hand-labeled dataset
python -m src.evaluate
```

The Spark stage reads `data/reviews.jsonl`, classifies every review through the
UDF, prints the resulting DataFrame, and can optionally write partitioned JSON:

```bash
python -m src.stage3_spark --input data/reviews.jsonl --output data/spark_out
```

## How to enable a model or API backend

```bash
# Small local Hugging Face sentiment model on CPU
pip install transformers torch --extra-index-url https://download.pytorch.org/whl/cpu
LLM_BACKEND=transformers python -m src.run

# Schema-constrained generation with Outlines, closest to the course
pip install outlines torch --extra-index-url https://download.pytorch.org/whl/cpu
LLM_BACKEND=outlines python -m src.stage2_structured

# OpenAI or Anthropic (keys are read from the environment)
pip install openai
LLM_BACKEND=openai OPENAI_API_KEY=sk-... python -m src.run

pip install anthropic
LLM_BACKEND=anthropic ANTHROPIC_API_KEY=sk-ant-... python -m src.run
```

The backend is the only thing that changes. The schema, validation, and Spark
job are identical across all of them.

## Sample input and extracted output

Input review from `data/reviews.jsonl`:

```json
{
  "review_id": "r001",
  "text": "These headphones are amazing. The sound is fantastic and the battery easily lasts a full workday. Best purchase all year.",
  "gold": "positive"
}
```

Structured, schema-validated output from stage 2:

```json
{ "sentiment": "positive" }
```

The same classification applied at scale by the Spark stage produces a row per
review:

```
+---------+------------------------------------------------------------+---------+
|review_id|                                                      review|sentiment|
+---------+------------------------------------------------------------+---------+
|     r001|These headphones are amazing. The sound is fantastic and ...| positive|
|     r002|The laptop charger broke after two weeks. Terrible build ...| negative|
+---------+------------------------------------------------------------+---------+
```

## Evaluation

`python -m src.evaluate` scores the selected backend against the 50 hand-labeled
reviews in the dataset. The default offline backend reaches 0.98 accuracy on
this set, which is the sanity check you would run before trusting a backend on a
large Spark job.

## Tests

```bash
pip install pytest
python -m pytest
```

The suite covers schema validation (valid labels accepted, invalid rejected),
the offline backend producing valid enum labels and directional sentiment, the
stage 1 and stage 2 entry points, the evaluation accuracy bar, and a real
end-to-end run of the Spark job.

## Project layout

```
src/
  schema.py               Pydantic model and JSON schema (shared source of truth)
  classifier.py           Pluggable backends: offline, transformers, outlines, API
  stage1_transformers.py  Simple inference (course file 01)
  stage2_structured.py    Schema-enforced structured output (course file 02)
  stage3_spark.py         LLM classification at scale on Spark (course file 03)
  evaluate.py             Accuracy against hand-labeled reviews
  run.py                  Runs all three stages
tests/                    pytest suite
data/reviews.jsonl        50 labeled reviews
```

All glory to God! ✝️❤️
