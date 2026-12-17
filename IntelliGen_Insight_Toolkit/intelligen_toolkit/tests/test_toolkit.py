"""
Automated tests - run with:  python -m pytest -v
The transformer tests use small fake pipelines so they run offline and fast.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from toolkit import nlp_engine, sentiment  # noqa: E402
from toolkit import transformer_engine as te  # noqa: E402

TEXT = ("Microsoft opened a new research centre in Edinburgh. The staff are excited. "
        "The centre will focus on machine learning and language models.")


# ------------------------------------------------------------------ NLP
def test_tokenise_counts_sentences():
    sentences, tokens = nlp_engine.tokenise(TEXT)
    assert len(sentences) == 3
    assert "Edinburgh" in tokens


def test_normalise_removes_stopwords_and_lemmatises():
    clean = nlp_engine.normalise(["The", "models", "are", "running", "!"])
    assert "the" not in clean and "are" not in clean
    assert "model" in clean            # plural -> singular


def test_entities_found():
    r = nlp_engine.analyse(TEXT)
    names = [e[0] for e in r.entities]
    assert "Edinburgh" in names


def test_summary_length():
    r = nlp_engine.analyse(TEXT, summary_sentences=2)
    assert len(r.summary) == 2


def test_empty_text_rejected():
    with pytest.raises(ValueError):
        nlp_engine.analyse("   ")


# ------------------------------------------------------------- sentiment
@pytest.mark.parametrize("text,expected", [
    ("I absolutely love this, it is fantastic!", "Positive"),
    ("This is terrible and I hate it.", "Negative"),
    ("The parcel is on the table.", "Neutral"),
])
def test_vader_labels(text, expected):
    assert sentiment.vader_sentiment(text).label == expected


def test_vader_handles_negation():
    assert sentiment.vader_sentiment("not good").score < 0


def test_classical_model_if_trained():
    if not sentiment.CLASSICAL_MODEL_PATH.exists():
        pytest.skip("model not trained")
    assert sentiment.classical_sentiment("a wonderful, moving and brilliant film").label == "Positive"
    assert sentiment.classical_sentiment("a dull, stupid and boring mess").label == "Negative"


# -------------------------------------------------------- neural network
def test_neural_network_if_trained():
    from toolkit import neural_net
    if not neural_net.WEIGHTS_PATH.exists():
        pytest.skip("model not trained")
    net = neural_net.NeuralSentiment()
    res = net.predict("An awful, boring and badly acted film.")
    assert res["label"] == "Negative"
    assert abs(sum(res["attention"]) - 1.0) < 1e-4      # attention is a probability distribution
    assert len(res["attention"]) == len(res["tokens"])


def test_clip_keeps_head_and_tail():
    from toolkit.neural_net import HEAD, TAIL, clip
    toks = [str(i) for i in range(1000)]
    out = clip(toks)
    assert len(out) == HEAD + TAIL and out[0] == "0" and out[-1] == "999"


# ------------------------------------------- transformers (mocked pipelines)
@pytest.fixture
def fake_pipelines(monkeypatch):
    fakes = {
        "sentiment": lambda text, **kw: [{"label": "POSITIVE", "score": 0.98}],
        "emotion": lambda text, **kw: [[{"label": "joy", "score": 0.7}, {"label": "anger", "score": 0.1},
                                        {"label": "neutral", "score": 0.2}]],
        "zero_shot": lambda text, candidate_labels, multi_label: {
            "sequence": text, "labels": candidate_labels[::-1], "scores": [0.9, 0.5][: len(candidate_labels)]},
        "ner": lambda text: [{"entity_group": "ORG", "score": 0.99, "word": "Amazon", "start": 0, "end": 6}],
    }
    monkeypatch.setattr(te, "_pipelines", fakes)
    return fakes


def test_transformer_parsing(fake_pipelines):
    r = te.analyse("Amazon delivered quickly", topics=["delivery", "price"])
    assert r["sentiment"] == {"label": "Positive", "confidence": 0.98}
    assert r["emotions"][0] == ("joy", 0.7)
    assert r["topics"][0] == ("price", 0.9)
    assert r["entities"][0]["type"] == "ORG"
