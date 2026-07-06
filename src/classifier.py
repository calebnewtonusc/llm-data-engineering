"""Provider-agnostic sentiment classifier used by all three pipeline stages.

The ZTM course runs Mistral-7B on a CUDA GPU with a Hugging Face token. That is
great in a Databricks GPU cluster but impossible to run in CI, a laptop demo, or
a portfolio review. This module keeps the same interface (text in, sentiment
label out) while making the backend pluggable and, by default, fully offline.

Backends, selected by the ``LLM_BACKEND`` environment variable:

* ``transformers``: a real Hugging Face transformer sentiment pipeline running
  on CPU (distilbert-base-uncased-finetuned-sst-2-english), the runnable
  analogue of the course's text-generation model. This is the DEFAULT so the
  pipeline performs genuine LLM sentiment analysis out of the box. Requires
  transformers and torch, and downloads the model (~268 MB) on first use.
* ``offline``: deterministic keyword rules. No model, no token, no network.
  Used as an explicit fallback (``LLM_BACKEND=offline``) so CI without network
  access and machines without the transformer stack still run every stage.
* ``outlines``: schema-constrained generation with a small CPU model.
* ``openai`` / ``anthropic``: optional API backends. Keys are read from the
  environment and never hardcoded, unlike the course's inline HF token.

Every backend returns one of the labels defined in ``schema.Sentiment``.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Protocol

from .schema import Sentiment, sentiment_json_schema

_POSITIVE_TERMS = frozenset(
    {
        "love",
        "loved",
        "great",
        "excellent",
        "amazing",
        "perfect",
        "fantastic",
        "wonderful",
        "best",
        "awesome",
        "happy",
        "delightful",
        "recommend",
        "durable",
        "comfortable",
        "reliable",
        "worth",
        "impressed",
        "smooth",
        "friendly",
        "helpful",
        "delicious",
        "beautiful",
    }
)

_NEGATIVE_TERMS = frozenset(
    {
        "hate",
        "hated",
        "terrible",
        "awful",
        "worst",
        "broke",
        "broken",
        "defective",
        "disappointed",
        "disappointing",
        "cheap",
        "flimsy",
        "useless",
        "refund",
        "waste",
        "poor",
        "dirty",
        "unreliable",
        "overpriced",
        "mediocre",
        "slow",
        "rude",
    }
)

_NEGATIONS = frozenset({"not", "no", "never", "isn't", "wasn't", "don't", "didn't", "won't"})
_WORD_RE = re.compile(r"[a-z']+")


class Classifier(Protocol):
    """Structural type every backend satisfies."""

    name: str

    def classify(self, text: str) -> str:
        """Return a sentiment label string for one piece of text."""
        ...


class OfflineRuleClassifier:
    """Deterministic keyword classifier. No model, no token, no network.

    Positive and negative term counts are compared with simple one-token
    negation handling. Ties resolve to positive, which matches the two-class
    enum used in the course (there is no neutral label).
    """

    name = "offline"

    def classify(self, text: str) -> str:
        """Classify text as positive or negative from keyword scores."""
        tokens = _WORD_RE.findall(text.lower())
        score = 0
        for index, token in enumerate(tokens):
            negated = index > 0 and tokens[index - 1] in _NEGATIONS
            if token in _POSITIVE_TERMS:
                score += -1 if negated else 1
            elif token in _NEGATIVE_TERMS:
                score += 1 if negated else -1
        return Sentiment.NEGATIVE.value if score < 0 else Sentiment.POSITIVE.value


DEFAULT_TRANSFORMER_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"


@lru_cache(maxsize=2)
def _load_sentiment_pipeline(model: str):
    """Build and cache a Hugging Face sentiment pipeline once per process.

    The pipeline (and therefore the model weights) is loaded lazily on first use
    and cached for the lifetime of the process. Under Spark this runs inside each
    executor, so the model is constructed once per worker and reused for every
    row that worker handles, mirroring the course's per-worker model loader.

    Args:
        model: Hugging Face model id to load for ``sentiment-analysis``.

    Returns:
        A ready-to-call transformers sentiment pipeline pinned to CPU.

    Raises:
        RuntimeError: If ``transformers``/``torch`` are not installed.
    """
    try:
        from transformers import pipeline
    except ImportError as exc:  # pragma: no cover - only without deps installed
        raise RuntimeError(
            "transformers backend requires 'transformers' and 'torch'. "
            "Install the CPU stack with: "
            "pip install torch --index-url https://download.pytorch.org/whl/cpu "
            "&& pip install transformers"
        ) from exc
    # device=-1 pins inference to CPU so the job runs anywhere, no GPU required.
    return pipeline("sentiment-analysis", model=model, device=-1)


class TransformersClassifier:
    """Real Hugging Face transformer sentiment pipeline running on CPU.

    This is the runnable-anywhere analogue of the course's Mistral-7B
    text-generation classifier: a distilled BERT fine-tuned on SST-2 that fits on
    CPU and needs no GPU or gated-model token. It is the default backend, so the
    pipeline performs genuine LLM sentiment analysis out of the box.
    """

    name = "transformers"

    def __init__(self, model: str = DEFAULT_TRANSFORMER_MODEL) -> None:
        """Bind to a cached sentiment pipeline, loading it on first use."""
        self._model = model
        self._pipeline = _load_sentiment_pipeline(model)

    def classify(self, text: str) -> str:
        """Return the model's label, mapped to the course two-class enum."""
        result = self._pipeline(text[:512])[0]
        label = str(result["label"]).lower()
        return Sentiment.POSITIVE.value if label == "positive" else Sentiment.NEGATIVE.value


class OutlinesTransformersClassifier:
    """Schema-constrained generation with Outlines, mirroring the course exactly.

    Uses ``outlines.generate.json`` against the same JSON schema the course
    builds, so the model can only emit a valid sentiment enum. Defaults to a
    small CPU model instead of the course's gated Mistral-7B so it can run
    without a Hugging Face token.
    """

    name = "outlines"

    def __init__(self, model: str = "HuggingFaceTB/SmolLM2-135M-Instruct") -> None:
        """Build an Outlines JSON generator bound to the sentiment schema."""
        try:
            import outlines
        except ImportError as exc:  # pragma: no cover - only without deps installed
            raise RuntimeError(
                "outlines backend requires 'outlines' and 'torch'. "
                "Install with: pip install outlines torch"
            ) from exc
        generator = outlines.models.transformers(model)
        self._generate_json = outlines.generate.json(generator, sentiment_json_schema())

    def classify(self, text: str) -> str:
        """Generate schema-constrained JSON and return its sentiment field."""
        prompt = (
            "Classify the following customer review as positive or negative.\n\n"
            f"Review:\n{text}\n"
        )
        output = self._generate_json(prompt, max_tokens=40)
        return str(output["sentiment"])


_API_INSTRUCTIONS = (
    "You are a sentiment classifier. Respond with exactly one word, "
    "either positive or negative, describing the customer review."
)


class ApiClassifier:
    """Optional OpenAI or Anthropic backend with keys read from the environment."""

    def __init__(self, provider: str) -> None:
        """Configure the classifier for the given provider name."""
        self.name = provider
        self._provider = provider

    def classify(self, text: str) -> str:
        """Call the configured provider and normalize its answer to the enum."""
        if self._provider == "openai":
            raw = self._call_openai(text)
        else:
            raw = self._call_anthropic(text)
        return Sentiment.NEGATIVE.value if "negative" in raw.lower() else Sentiment.POSITIVE.value

    def _call_openai(self, text: str) -> str:
        """Invoke the OpenAI Chat Completions API."""
        from openai import OpenAI

        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        response = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[
                {"role": "system", "content": _API_INSTRUCTIONS},
                {"role": "user", "content": text},
            ],
        )
        return response.choices[0].message.content or ""

    def _call_anthropic(self, text: str) -> str:
        """Invoke the Anthropic Messages API."""
        import anthropic

        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        response = client.messages.create(
            model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
            max_tokens=16,
            system=_API_INSTRUCTIONS,
            messages=[{"role": "user", "content": text}],
        )
        parts = [block.text for block in response.content if getattr(block, "type", None) == "text"]
        return " ".join(parts)


def get_classifier(name: str | None = None) -> Classifier:
    """Return a classifier for ``name`` or the ``LLM_BACKEND`` environment var.

    Args:
        name: Explicit backend name. When ``None``, ``LLM_BACKEND`` is read,
            defaulting to ``transformers`` so the pipeline runs a real Hugging
            Face transformer. Set ``LLM_BACKEND=offline`` for the network-free
            keyword fallback used in CI.

    Returns:
        A classifier implementing the ``Classifier`` protocol.

    Raises:
        ValueError: If the backend name is not recognized.
    """
    resolved = (name or os.environ.get("LLM_BACKEND", "transformers")).strip().lower()
    if resolved == "offline":
        return OfflineRuleClassifier()
    if resolved == "transformers":
        return TransformersClassifier()
    if resolved == "outlines":
        return OutlinesTransformersClassifier()
    if resolved in {"openai", "anthropic"}:
        return ApiClassifier(resolved)
    raise ValueError(
        f"Unknown backend '{resolved}'. Use: offline, transformers, outlines, openai, anthropic."
    )
