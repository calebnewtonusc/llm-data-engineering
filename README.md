# LLM Data Engineering

Three data engineering patterns for working with large language models, built to
mirror the ZTM Data Engineering course section on LLMs
(`06-data-eng-with-llms`). The default pipeline runs a real Hugging Face
transformer for sentiment analysis on CPU, with a network-free rule-based
fallback so continuous integration still passes with no downloads.

1. Simple transformers inference: classify a review with a real text model.
2. Schema-enforced structured output: constrain the model to a JSON schema with
   Outlines and validate the result with Pydantic.
3. The flagship: run the LLM classifier at scale across a Spark DataFrame using a
   UDF that loads its model once per worker.

The default sentiment backend is a genuine transformer,
`distilbert-base-uncased-finetuned-sst-2-english`, loaded through the Hugging
Face `transformers` `pipeline("sentiment-analysis")`. On the 50 hand-labeled
reviews in this repo it reaches 1.00 accuracy (50/50).

The course versions run Mistral-7B on a CUDA GPU inside Databricks and require a
Hugging Face token. This project keeps the same interface and teaching points but
runs a small, ungated transformer on CPU so the exact same LLM pipeline is
runnable on a laptop, in a portfolio review, and in CI, with no GPU, no token,
and no API key. When the transformer stack is not installed, or for a
network-free CI run, set `LLM_BACKEND=offline` for a deterministic keyword
classifier that keeps every stage working.

## Architecture

```mermaid
flowchart LR
    A[Unstructured review text] --> B{Pluggable classifier backend}
    B -->|default| D[HuggingFace transformer CPU distilbert SST-2]
    B -->|fallback| C[Offline rule engine]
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
`transformers`, a real Hugging Face transformer running on CPU.

| Backend       | `LLM_BACKEND`  | Requirements                     | Notes                                                    |
| ------------- | -------------- | -------------------------------- | -------------------------------------------------------- |
| Transformer   | `transformers` | `transformers`, `torch`          | Real distilbert SST-2 model on CPU. The default.         |
| Offline rules | `offline`      | none beyond core                 | Deterministic keyword scoring. Network-free CI fallback. |
| Outlines      | `outlines`     | `outlines`, `torch`              | Schema-constrained generation, mirrors the course.       |
| OpenAI        | `openai`       | `openai`, `OPENAI_API_KEY`       | Key read from the environment, never hardcoded.          |
| Anthropic     | `anthropic`    | `anthropic`, `ANTHROPIC_API_KEY` | Key read from the environment, never hardcoded.          |

## Tech stack

- Python 3.11
- Hugging Face transformers + PyTorch (CPU) for the default LLM sentiment model
- Pydantic 2 for the schema and validation
- PySpark 3.5 for distributed classification
- Outlines for schema-constrained generation (optional backend)
- pytest for the test suite

## How to run (real transformer, the default)

The default backend downloads and runs a real Hugging Face transformer, so
install the CPU stack first. No API key is needed.

```bash
pip install -r requirements.txt

# Install the CPU transformer stack (torch CPU wheel + transformers)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers

# Run all three stages end to end (uses the real distilbert SST-2 transformer)
python -m src.run

# Or run a single stage
python -m src.stage1_transformers
python -m src.stage2_structured
python -m src.stage3_spark

# Score the transformer against the hand-labeled dataset
python -m src.evaluate
```

Requirements and sizing:

- CPU only. No GPU or CUDA needed; inference is pinned to CPU.
- First run downloads the model (`distilbert-base-uncased-finetuned-sst-2-english`),
  about 268 MB, into the Hugging Face cache. It is reused on later runs.
- The Spark stage sets `PYSPARK_PYTHON`, `PYSPARK_DRIVER_PYTHON`, and `JAVA_HOME`
  automatically, and needs a JDK (Java 17+; developed against Temurin 21).

The Spark stage reads `data/reviews.jsonl`, classifies every review through the
UDF, which lazy-loads the transformer once per worker, prints the resulting
DataFrame, and can optionally write partitioned JSON:

```bash
python -m src.stage3_spark --input data/reviews.jsonl --output data/spark_out
```

## Fallback and other backends

```bash
# Network-free deterministic fallback for CI or machines without the stack
LLM_BACKEND=offline python -m src.run

# Schema-constrained generation with Outlines, closest to the course
pip install outlines torch --extra-index-url https://download.pytorch.org/whl/cpu
LLM_BACKEND=outlines python -m src.stage2_structured

# OpenAI or Anthropic (keys are read from the environment, never hardcoded)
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
reviews in the dataset. The default transformer backend
(`distilbert-base-uncased-finetuned-sst-2-english`) reaches 1.00 accuracy
(50/50) on this set. The offline fallback reaches 0.98. This is the sanity check
you would run before trusting a backend on a large Spark job.

## Tests

```bash
pip install pytest
python -m pytest
```

The suite covers schema validation (valid labels accepted, invalid rejected),
the real transformer backend producing correct directional sentiment when the
model is available (and skipping cleanly when it is not), the offline fallback
producing valid enum labels and clearing its accuracy bar, the stage 1 and stage
2 entry points, and a real end-to-end run of the Spark job.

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
