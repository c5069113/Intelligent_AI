# IntelliGen Insight – Customer Feedback Intelligence Toolkit

An AI/ML toolkit that turns unstructured customer feedback (emails, reviews, app comments) into
actionable insight. It covers the three required elements and one advanced element:

| # | Element | Implementation | File |
|---|---------|----------------|------|
| 1 | Natural Language Processing | NLTK pipeline: tokenisation, stop-word removal, lemmatisation, POS tagging, named entity recognition, keyword extraction, extractive summarisation, readability | `toolkit/nlp_engine.py` |
| 2 | Sentiment analysis | VADER lexicon model + TF-IDF / Logistic Regression ML model, sentence-level scoring | `toolkit/sentiment.py` |
| 3 | Neural network / deep learning | Bidirectional LSTM with an attention layer, built and trained from scratch in PyTorch, with attention-based explanations | `toolkit/neural_net.py` |
| ★ | Advanced element | Pre-trained Transformers (Hugging Face): DistilBERT sentiment, DistilRoBERTa 7-emotion detection, zero-shot topic classification, BERT NER | `toolkit/transformer_engine.py` |

Two interfaces share the same code: a **web app** (`app.py`, Streamlit) and a **command-line tool** (`cli.py`).

---

## 1. Installation

Requires Python 3.10 or newer.

```bash
# 1. create and activate a virtual environment
python -m venv .venv
# Windows:       .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate

# 2. install the libraries
pip install -r requirements.txt

# 3. download the NLTK language data and training corpus (one-off, ~20 MB)
python setup_data.py

# 4. train the ML and neural-network models (about 1 minute on a laptop CPU)
python train_models.py
```

Expected output of step 4 (numbers vary slightly between machines):

```
1) Classical ML: TF-IDF + Logistic Regression
Test accuracy: 0.853
2) Deep learning: BiLSTM + Attention (PyTorch)
Vocabulary: 12,703 words | Parameters: 1,355,550 | Train/Val/Test: 1400/300/300
Epoch  1 | train loss 0.693 acc 0.525 | val loss 0.689 acc 0.500
...
Epoch  5 | train loss 0.369 acc 0.846 | val loss 0.449 acc 0.817
...
Early stopping: validation loss has not improved for 3 epochs.
Test accuracy (best checkpoint): 0.767
```

It creates `models/` (trained models) and `reports/` (training curves and confusion matrices as PNGs).

## 2. Running the web application

```bash
streamlit run app.py
```

Your browser opens at http://localhost:8501. The app has five tabs:

1. **NLP analysis**: paste text, click *Analyse text*. Shows statistics, a summary, a keyword chart, a word-class chart, named entities and POS tags.
2. **Sentiment**: compares VADER, the ML model and the neural network side by side, with a sentence-by-sentence chart.
3. **Neural network**: predicts a review and draws an **attention map** that highlights the words the network relied on. Also shows test accuracy, loss/accuracy curves and a confusion matrix.
4. **Transformers (advanced)**: sentiment, emotions, zero-shot topics (you type the topic labels) and entities. *The first run downloads about 1 GB of models from Hugging Face, so it needs an internet connection and a few minutes.*
5. **Batch dashboard**: upload a CSV (or use `data/sample_reviews.csv`) to score every comment and view the sentiment share, sentiment per channel and the most common words in negative feedback. You can download the scored CSV.

## 3. Running from the command line (no IDE)

```bash
python cli.py nlp "Apple opened a new office in London. Tim Cook said the staff were delighted."
python cli.py sentiment "The delivery was late. However, the support team was brilliant."
python cli.py explain "An awful, boring film with a wasted cast."
python cli.py transformer "My parcel never arrived and nobody replied." --topics "delivery, billing, refund"
python cli.py batch data/sample_reviews.csv --column review --out reports/scored.csv
python cli.py nlp --file article.txt          # read text from a file
echo "Great service!" | python cli.py sentiment   # pipe text in
python cli.py --help                         # list every command
```

Example output (`sentiment`):

```
SENTIMENT - MODEL COMPARISON
  VADER (lexicon)             Positive   compound = +0.758
  TF-IDF + LogReg (ML)        Negative   P(positive) = 0.477
  BiLSTM + Attention (DL)     Positive   P(positive) = 0.935
SENTENCE-LEVEL SENTIMENT (VADER)
  [Neutral  +0.00] The delivery was late.
  [Positive +0.76] However, the support team was brilliant and fixed everything quickly.
```

## 4. Running inside an IDE (VS Code / PyCharm)

1. Open the `intelligen_toolkit` folder.
2. Select the `.venv` interpreter (VS Code: *Python: Select Interpreter*).
3. Run `train_models.py` with the Run button, or set breakpoints in `toolkit/neural_net.py` and debug training step by step.
4. To launch the web app from the IDE, add a run configuration with module `streamlit` and arguments `run app.py`.

## 5. Tests

```bash
python -m pytest -v
```

13 tests cover the NLP pipeline, VADER labels and negation, both trained models, the attention distribution, and the transformer output parsing. The transformer tests use mocked pipelines, so they run offline.

## 6. Project structure

```
intelligen_toolkit/
├── app.py                  Streamlit web application
├── cli.py                  command-line interface
├── train_models.py         trains both models, saves charts
├── setup_data.py           downloads NLTK data
├── requirements.txt
├── toolkit/
│   ├── nlp_engine.py       (1) NLP pipeline
│   ├── sentiment.py        (2) VADER + TF-IDF/LogReg
│   ├── neural_net.py       (3) PyTorch BiLSTM + attention
│   ├── transformer_engine.py (★) Hugging Face transformers
│   └── data.py             dataset loader
├── data/sample_reviews.csv 20 sample customer comments
├── models/                 trained models (created by train_models.py)
├── reports/                charts and scored CSVs
├── screenshots/            screenshots for the report
└── tests/test_toolkit.py
```

## 7. Results on the same 300-review held-out test set

| Model | Test accuracy | Training data needed | Explainability |
|-------|---------------|----------------------|----------------|
| VADER (lexicon) | not trained (rule-based) | none | word-level lexicon scores |
| TF-IDF + Logistic Regression | **85.3%** | 1,700 reviews | per-word coefficients |
| BiLSTM + attention (from scratch) | 76.7% | 1,400 + 300 validation | attention map |
| DistilBERT (pre-trained transformer) | ~91% on SST-2 (published) | none from us (transfer learning) | limited |

The from-scratch network overfits after about 5 epochs (training accuracy reaches 96%, validation peaks around 82%), and early stopping keeps the best checkpoint. With only 2,000 labelled reviews, the simpler linear model generalises better. That is why the advanced element uses **transfer learning**: models pre-trained on very large corpora reach higher accuracy without needing more labelled data.

## 8. Known limitations (useful for the report)

- NLTK's statistical NER mislabels some entities (for example, "Apple" as PERSON and "Priya" as GPE). The transformer NER handles these better.
- VADER misreads mild or mixed comments (for example, "Nothing special, but it does the job" scores slightly negative).
- The ML and neural models were trained on film reviews, so they carry a domain-shift risk on retail feedback.
- The transformers need an internet connection for the first download, use more memory and CPU, and are less transparent.

## Datasets and models
- Pang, B. and Lee, L. (2004) *movie_reviews* polarity dataset v2.0, distributed with NLTK.
- Hutto, C.J. and Gilbert, E. (2014) VADER, ICWSM.
- Hugging Face models: `distilbert/distilbert-base-uncased-finetuned-sst-2-english`, `j-hartmann/emotion-english-distilroberta-base`, `typeform/distilbert-base-uncased-mnli`, `dslim/bert-base-NER`.
