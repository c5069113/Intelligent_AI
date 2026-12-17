"""
transformer_engine.py - Advanced AI/ML element: pre-trained Transformer models

Uses the Hugging Face `transformers` library to apply recent large pre-trained
language models (the same architecture family as BERT and GPT) to the
customer-feedback problem. These models were pre-trained on billions of words
and then fine-tuned, so they understand context far better than the
from-scratch network (transfer learning).

Capabilities:
    * Sentiment    - DistilBERT fine-tuned on SST-2
    * Emotion      - DistilRoBERTa fine-tuned on 6 emotion datasets (7 emotions)
    * Zero-shot topic classification - DistilBERT-MNLI: assigns ANY labels you type,
      with no training data (useful for routing tickets: "billing", "delivery"...)
    * Named entities - BERT fine-tuned on CoNLL-2003 (PER, ORG, LOC, MISC)

Models are downloaded from the Hugging Face Hub the first time each one is used
(roughly 250-450 MB each) and cached locally (~/.cache/huggingface) afterwards.
"""

from __future__ import annotations

MODELS = {
    "sentiment": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    "emotion": "j-hartmann/emotion-english-distilroberta-base",
    "zero_shot": "typeform/distilbert-base-uncased-mnli",
    "ner": "dslim/bert-base-NER",
}

DEFAULT_TOPICS = ["product quality", "delivery", "customer service", "price", "billing", "website"]

_pipelines: dict = {}


def available() -> tuple[bool, str]:
    """Check the optional dependencies are installed."""
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401
        return True, "ok"
    except ImportError as exc:
        return False, f"Missing package: {exc.name}. Install with: pip install transformers torch"


def _get(task: str):
    """Lazily create (and cache) a pipeline so each model is loaded only once."""
    if task not in _pipelines:
        from transformers import pipeline

        if task == "sentiment":
            _pipelines[task] = pipeline("text-classification", model=MODELS[task])
        elif task == "emotion":
            _pipelines[task] = pipeline("text-classification", model=MODELS[task], top_k=None)
        elif task == "zero_shot":
            _pipelines[task] = pipeline("zero-shot-classification", model=MODELS[task])
        elif task == "ner":
            _pipelines[task] = pipeline("token-classification", model=MODELS[task], aggregation_strategy="simple")
        else:
            raise ValueError(f"Unknown task {task}")
    return _pipelines[task]


def _flatten(result):
    # text-classification can return [dict] or [[dict, ...]] depending on top_k and version
    while isinstance(result, list) and result and isinstance(result[0], list):
        result = result[0]
    return result


def transformer_sentiment(text: str) -> dict:
    out = _flatten(_get("sentiment")(text, truncation=True))[0]
    label = out["label"].upper()
    return {"label": "Positive" if label.startswith("POS") else "Negative", "confidence": float(out["score"])}


def emotions(text: str) -> list[tuple[str, float]]:
    out = _flatten(_get("emotion")(text, truncation=True))
    return sorted(((d["label"], float(d["score"])) for d in out), key=lambda t: t[1], reverse=True)


def classify_topics(text: str, topics: list[str] | None = None, multi_label: bool = True) -> list[tuple[str, float]]:
    topics = topics or DEFAULT_TOPICS
    out = _get("zero_shot")(text, candidate_labels=topics, multi_label=multi_label)
    return list(zip(out["labels"], (float(s) for s in out["scores"])))


def transformer_entities(text: str) -> list[dict]:
    out = _get("ner")(text)
    return [{"entity": d["word"], "type": d["entity_group"], "score": round(float(d["score"]), 3)} for d in out]


def analyse(text: str, topics: list[str] | None = None) -> dict:
    """Run all four transformer models on one text."""
    return {
        "sentiment": transformer_sentiment(text),
        "emotions": emotions(text),
        "topics": classify_topics(text, topics),
        "entities": transformer_entities(text),
    }
