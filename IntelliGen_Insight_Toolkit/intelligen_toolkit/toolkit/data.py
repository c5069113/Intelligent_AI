"""data.py - dataset loading shared by the ML and deep-learning components."""

from __future__ import annotations

import random


def load_movie_reviews(seed: int = 42) -> tuple[list[str], list[int]]:
    """
    Load the NLTK movie_reviews corpus (Pang & Lee, 2004):
    1,000 positive and 1,000 negative film reviews.
    Returns (texts, labels) with label 1 = positive, 0 = negative.
    """
    from nltk.corpus import movie_reviews

    docs = []
    for category in ("neg", "pos"):
        for fid in movie_reviews.fileids(category):
            docs.append((movie_reviews.raw(fid), 1 if category == "pos" else 0))
    random.Random(seed).shuffle(docs)
    texts, labels = zip(*docs)
    return list(texts), list(labels)
