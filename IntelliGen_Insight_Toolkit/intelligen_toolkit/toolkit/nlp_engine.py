"""
nlp_engine.py - Natural Language Processing component (Requirement 1)

Implements a classic NLP pipeline using NLTK:
    1. Sentence segmentation and word tokenisation
    2. Stop-word removal and lemmatisation (text normalisation)
    3. Part-of-speech (POS) tagging
    4. Named Entity Recognition (NER)
    5. Keyword extraction (frequency-based, after normalisation)
    6. Extractive summarisation (sentence scoring by keyword weight)
    7. Basic text statistics (lexical diversity, readability)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Human-readable names for the most common Penn Treebank POS tags
POS_NAMES = {
    "NN": "Noun", "NNS": "Noun (plural)", "NNP": "Proper noun", "NNPS": "Proper noun (plural)",
    "VB": "Verb", "VBD": "Verb (past)", "VBG": "Verb (gerund)", "VBN": "Verb (past participle)",
    "VBP": "Verb (present)", "VBZ": "Verb (3rd person)", "JJ": "Adjective", "JJR": "Adjective (comparative)",
    "JJS": "Adjective (superlative)", "RB": "Adverb", "PRP": "Pronoun", "DT": "Determiner",
    "IN": "Preposition", "CC": "Conjunction", "CD": "Number", "MD": "Modal",
}

_LEMMATIZER = WordNetLemmatizer()


def _stopwords() -> set[str]:
    return set(stopwords.words("english"))


@dataclass
class NLPResult:
    sentences: list[str]
    tokens: list[str]
    clean_tokens: list[str]
    pos_tags: list[tuple[str, str]]
    entities: list[tuple[str, str]]
    keywords: list[tuple[str, int]]
    summary: list[str]
    stats: dict = field(default_factory=dict)


def tokenise(text: str) -> tuple[list[str], list[str]]:
    """Split text into sentences and word tokens."""
    sentences = nltk.sent_tokenize(text)
    tokens = nltk.word_tokenize(text)
    return sentences, tokens


def normalise(tokens: list[str]) -> list[str]:
    """Lower-case, keep alphabetic tokens, drop stop words, lemmatise."""
    stops = _stopwords()
    return [
        _LEMMATIZER.lemmatize(t.lower())
        for t in tokens
        if t.isalpha() and t.lower() not in stops and len(t) > 2
    ]


def pos_tag(tokens: list[str]) -> list[tuple[str, str]]:
    """Tag each token with its part of speech (Penn Treebank tag set)."""
    return nltk.pos_tag(tokens)


def named_entities(pos_tags: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Chunk POS-tagged tokens into named entities (PERSON, ORGANIZATION, GPE...)."""
    tree = nltk.ne_chunk(pos_tags, binary=False)
    entities = []
    for subtree in tree:
        if hasattr(subtree, "label"):
            name = " ".join(tok for tok, _ in subtree.leaves())
            entities.append((name, subtree.label()))
    # de-duplicate while keeping order
    seen, unique = set(), []
    for ent in entities:
        if ent not in seen:
            seen.add(ent)
            unique.append(ent)
    return unique


def keywords(clean_tokens: list[str], top_n: int = 10) -> list[tuple[str, int]]:
    """Return the most frequent content words."""
    return Counter(clean_tokens).most_common(top_n)


def summarise(sentences: list[str], clean_tokens: list[str], n_sentences: int = 2) -> list[str]:
    """
    Extractive summary: each sentence is scored by the summed normalised
    frequency of its content words (divided by length to avoid favouring
    long sentences). The top sentences are returned in original order.
    """
    if len(sentences) <= n_sentences:
        return sentences
    freq = Counter(clean_tokens)
    if not freq:
        return sentences[:n_sentences]
    max_f = max(freq.values())
    weights = {w: c / max_f for w, c in freq.items()}

    scores = []
    for idx, sent in enumerate(sentences):
        words = normalise(nltk.word_tokenize(sent))
        if not words:
            continue
        score = sum(weights.get(w, 0) for w in words) / math.sqrt(len(words))
        scores.append((score, idx))
    top = sorted(sorted(scores, reverse=True)[:n_sentences], key=lambda x: x[1])
    return [sentences[i] for _, i in top]


def _syllables(word: str) -> int:
    word = word.lower()
    groups = re.findall(r"[aeiouy]+", word)
    count = len(groups)
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def text_stats(sentences: list[str], tokens: list[str]) -> dict:
    words = [t for t in tokens if t.isalpha()]
    n_words, n_sent = len(words), max(len(sentences), 1)
    syllables = sum(_syllables(w) for w in words)
    # Flesch Reading Ease: higher = easier to read (60-70 is plain English)
    flesch = 206.835 - 1.015 * (n_words / n_sent) - 84.6 * (syllables / max(n_words, 1)) if n_words else 0.0
    return {
        "sentences": len(sentences),
        "words": n_words,
        "unique_words": len({w.lower() for w in words}),
        "lexical_diversity": round(len({w.lower() for w in words}) / n_words, 3) if n_words else 0.0,
        "avg_sentence_length": round(n_words / n_sent, 1),
        "flesch_reading_ease": round(flesch, 1),
    }


def analyse(text: str, top_n: int = 10, summary_sentences: int = 2) -> NLPResult:
    """Run the full NLP pipeline on a piece of text."""
    if not text or not text.strip():
        raise ValueError("Input text is empty.")
    sentences, tokens = tokenise(text)
    clean = normalise(tokens)
    tags = pos_tag(tokens)
    return NLPResult(
        sentences=sentences,
        tokens=tokens,
        clean_tokens=clean,
        pos_tags=tags,
        entities=named_entities(tags),
        keywords=keywords(clean, top_n),
        summary=summarise(sentences, clean, summary_sentences),
        stats=text_stats(sentences, tokens),
    )


def pos_distribution(pos_tags: list[tuple[str, str]]) -> dict[str, int]:
    """Count tokens per broad word class (Noun, Verb, Adjective, Adverb, Other)."""
    groups = Counter()
    for _, tag in pos_tags:
        if tag.startswith("NN"):
            groups["Noun"] += 1
        elif tag.startswith("VB"):
            groups["Verb"] += 1
        elif tag.startswith("JJ"):
            groups["Adjective"] += 1
        elif tag.startswith("RB"):
            groups["Adverb"] += 1
        elif tag[0].isalpha():
            groups["Other"] += 1
    return dict(groups)
