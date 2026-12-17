"""
setup_data.py - one-off download of the NLTK data the toolkit needs.

Usage:
    python setup_data.py
"""

import nltk

PACKAGES = [
    "punkt", "punkt_tab",                 # sentence / word tokeniser
    "stopwords",                          # English stop-word list
    "wordnet", "omw-1.4",                 # lemmatiser dictionary
    "averaged_perceptron_tagger_eng",     # part-of-speech tagger
    "maxent_ne_chunker_tab", "words",     # named entity recogniser
    "movie_reviews",                      # 2,000 labelled reviews for training
]

if __name__ == "__main__":
    for pkg in PACKAGES:
        ok = nltk.download(pkg, quiet=True)
        print(f"{pkg:<34}{'OK' if ok else 'FAILED'}")
