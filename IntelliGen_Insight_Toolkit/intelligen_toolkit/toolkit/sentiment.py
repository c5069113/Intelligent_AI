"""
sentiment.py - Sentiment Analysis component (Requirement 2)

Two complementary approaches are provided so their behaviour can be compared:

1. Lexicon / rule-based: VADER (Valence Aware Dictionary and sEntiment Reasoner).
   No training needed; handles negation ("not good"), intensifiers ("very"),
   capitals ("GREAT") and punctuation ("!!!"). Good for short, informal text.

2. Machine learning: TF-IDF features + Logistic Regression, trained on the
   NLTK movie_reviews corpus (2,000 labelled reviews). Learns domain vocabulary
   from data and gives a calibrated probability.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import nltk
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .data import load_movie_reviews

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
CLASSICAL_MODEL_PATH = MODEL_DIR / "tfidf_logreg.joblib"

_VADER = SentimentIntensityAnalyzer()


@dataclass
class SentimentResult:
    label: str          # Positive / Negative / Neutral
    score: float        # -1 .. +1 (VADER compound) or P(positive) for ML models
    detail: dict


def label_from_compound(compound: float) -> str:
    # Thresholds recommended by the VADER authors (Hutto & Gilbert, 2014)
    if compound >= 0.05:
        return "Positive"
    if compound <= -0.05:
        return "Negative"
    return "Neutral"


def vader_sentiment(text: str) -> SentimentResult:
    scores = _VADER.polarity_scores(text)
    return SentimentResult(label_from_compound(scores["compound"]), scores["compound"], scores)


def sentence_sentiment(text: str) -> list[dict]:
    """Sentence-by-sentence VADER scores - shows *where* the sentiment comes from."""
    rows = []
    for sent in nltk.sent_tokenize(text):
        s = _VADER.polarity_scores(sent)
        rows.append({"sentence": sent, "compound": s["compound"], "label": label_from_compound(s["compound"])})
    return rows


# ---------------------------------------------------------------- classical ML
def train_classical(seed: int = 42) -> dict:
    """
    Train TF-IDF + Logistic Regression and save it. Returns evaluation metrics.
    Uses the SAME held-out 15% test set as the neural network so the two
    models can be compared fairly (train = first 85%, test = last 15%).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.pipeline import Pipeline

    texts, labels = load_movie_reviews(seed)
    cut = int(0.85 * len(texts))
    x_tr, x_te, y_tr, y_te = texts[:cut], texts[cut:], labels[:cut], labels[cut:]

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000, sublinear_tf=True)),
        ("clf", LogisticRegression(C=10, max_iter=2000)),
    ])
    model.fit(x_tr, y_tr)
    pred = model.predict(x_te)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, CLASSICAL_MODEL_PATH)
    return {
        "accuracy": accuracy_score(y_te, pred),
        "report": classification_report(y_te, pred, target_names=["Negative", "Positive"]),
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
    }


_classical_cache = None


def classical_sentiment(text: str) -> SentimentResult:
    global _classical_cache
    if _classical_cache is None:
        if not CLASSICAL_MODEL_PATH.exists():
            raise FileNotFoundError("Classical model not trained yet. Run: python train_models.py")
        _classical_cache = joblib.load(CLASSICAL_MODEL_PATH)
    p_pos = float(_classical_cache.predict_proba([text])[0][1])
    return SentimentResult("Positive" if p_pos >= 0.5 else "Negative", p_pos, {"p_positive": p_pos})


def top_features(n: int = 15) -> dict[str, list[tuple[str, float]]]:
    """Most influential words for each class - makes the ML model explainable."""
    model = _classical_cache or joblib.load(CLASSICAL_MODEL_PATH)
    vocab = model.named_steps["tfidf"].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_[0]
    order = coefs.argsort()
    return {
        "Positive": [(vocab[i], round(float(coefs[i]), 3)) for i in order[::-1][:n]],
        "Negative": [(vocab[i], round(float(coefs[i]), 3)) for i in order[:n]],
    }
