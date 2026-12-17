"""
neural_net.py - Neural Network / Deep Learning component (Requirement 3)

A recurrent neural network built from scratch in PyTorch:

    tokens -> Embedding(100) -> Bidirectional LSTM(64x2) -> Attention -> Dropout -> Dense(1) -> sigmoid

* Embedding layer learns a dense 100-d vector for each word in the vocabulary.
* The bidirectional LSTM reads the review left-to-right and right-to-left, so
  each word's representation reflects the context on both sides.
* The attention layer learns a weight for every word and builds the review
  representation as a weighted average. Those weights are returned with each
  prediction, which shows which words the network relied on (explainability).

Trained on the NLTK movie_reviews corpus with an 70/15/15 train/validation/test
split and early stopping on validation loss.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .data import load_movie_reviews

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
WEIGHTS_PATH = MODEL_DIR / "bilstm_attention.pt"
META_PATH = MODEL_DIR / "bilstm_meta.json"

PAD, UNK = "<pad>", "<unk>"
HEAD, TAIL = 200, 200          # keep the first 200 and last 200 tokens of long reviews
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[!?]")


def simple_tokenise(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def clip(tokens: list[str]) -> list[str]:
    # Reviews often state the verdict at the start and the end, so keep both.
    return tokens if len(tokens) <= HEAD + TAIL else tokens[:HEAD] + tokens[-TAIL:]


class Vocabulary:
    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {w: i for i, w in enumerate(itos)}

    @classmethod
    def build(cls, token_lists, min_freq: int = 3, max_size: int = 20000):
        counts = Counter(t for toks in token_lists for t in toks)
        words = [w for w, c in counts.most_common(max_size) if c >= min_freq]
        return cls([PAD, UNK] + words)

    def encode(self, tokens: list[str]) -> list[int]:
        unk = self.stoi[UNK]
        return [self.stoi.get(t, unk) for t in tokens]

    def __len__(self):
        return len(self.itos)


class BiLSTMAttention(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 100, hidden: int = 64, dropout: float = 0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(0.3)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(hidden * 2, 1)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden * 2, 1)

    def forward(self, x):
        mask = x != 0                                         # (B, T) True for real tokens
        h, _ = self.lstm(self.emb_drop(self.embedding(x)))    # (B, T, 2H)
        scores = self.attn(torch.tanh(h)).squeeze(-1)         # (B, T)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1)                # attention distribution
        context = (h * weights.unsqueeze(-1)).sum(dim=1)      # (B, 2H)
        return self.out(self.drop(context)).squeeze(-1), weights


def _pad(batch: list[list[int]]) -> torch.Tensor:
    longest = max(len(s) for s in batch)
    arr = np.zeros((len(batch), longest), dtype=np.int64)
    for i, seq in enumerate(batch):
        arr[i, : len(seq)] = seq
    return torch.from_numpy(arr)


def _batches(seqs, labels, batch_size, shuffle, rng):
    idx = np.arange(len(seqs))
    if shuffle:
        rng.shuffle(idx)
    for start in range(0, len(idx), batch_size):
        chunk = idx[start : start + batch_size]
        yield _pad([seqs[i] for i in chunk]), torch.tensor([labels[i] for i in chunk], dtype=torch.float32)


def _evaluate(model, seqs, labels, loss_fn, batch_size=64):
    model.eval()
    total_loss, preds = 0.0, []
    with torch.no_grad():
        for xb, yb in _batches(seqs, labels, batch_size, False, None):
            logits, _ = model(xb)
            total_loss += loss_fn(logits, yb).item() * len(yb)
            preds.extend((torch.sigmoid(logits) >= 0.5).int().tolist())
    acc = float(np.mean(np.array(preds) == np.array(labels)))
    return total_loss / len(labels), acc, preds


def train(epochs: int = 15, batch_size: int = 32, lr: float = 2e-3, patience: int = 3, seed: int = 42,
          log=print) -> dict:
    """Train the network, save the best weights and return metrics + training history."""
    from sklearn.metrics import classification_report, confusion_matrix

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(max(torch.get_num_threads(), 1))

    texts, labels = load_movie_reviews(seed)
    tokens = [clip(simple_tokenise(t)) for t in texts]
    n = len(tokens)
    n_tr, n_va = int(0.70 * n), int(0.15 * n)
    tr, va, te = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(n_tr + n_va, n)

    vocab = Vocabulary.build(tokens[tr])                     # vocabulary from TRAINING data only
    seqs = [vocab.encode(t) for t in tokens]
    x_tr, y_tr = seqs[tr], labels[tr]
    x_va, y_va = seqs[va], labels[va]
    x_te, y_te = seqs[te], labels[te]

    model = BiLSTMAttention(len(vocab))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()
    n_params = sum(p.numel() for p in model.parameters())
    log(f"Vocabulary: {len(vocab):,} words | Parameters: {n_params:,} | "
        f"Train/Val/Test: {len(x_tr)}/{len(x_va)}/{len(x_te)}")

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val, best_state, bad_epochs = float("inf"), None, 0
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running, correct = 0.0, 0
        for xb, yb in _batches(x_tr, y_tr, batch_size, True, rng):
            opt.zero_grad()
            logits, _ = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # prevents exploding gradients in the LSTM
            opt.step()
            running += loss.item() * len(yb)
            correct += ((torch.sigmoid(logits) >= 0.5).float() == yb).sum().item()
        tr_loss, tr_acc = running / len(y_tr), correct / len(y_tr)
        va_loss, va_acc, _ = _evaluate(model, x_va, y_va, loss_fn)

        for k, v in zip(history, (epoch, tr_loss, tr_acc, va_loss, va_acc)):
            history[k].append(round(v, 4) if isinstance(v, float) else v)
        log(f"Epoch {epoch:2d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
            f"val loss {va_loss:.3f} acc {va_acc:.3f} | {time.time() - start:5.1f}s")

        if va_loss < best_val - 1e-4:
            best_val, bad_epochs = va_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log(f"Early stopping: validation loss has not improved for {patience} epochs.")
                break

    model.load_state_dict(best_state)
    te_loss, te_acc, te_pred = _evaluate(model, x_te, y_te, loss_fn)
    log(f"Test accuracy (best checkpoint): {te_acc:.3f}")

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    meta = {
        "vocab": vocab.itos,
        "history": history,
        "test_accuracy": te_acc,
        "test_loss": te_loss,
        "confusion_matrix": confusion_matrix(y_te, te_pred).tolist(),
        "report": classification_report(y_te, te_pred, target_names=["Negative", "Positive"]),
        "parameters": n_params,
        "training_seconds": round(time.time() - start, 1),
    }
    META_PATH.write_text(json.dumps(meta))
    return meta


class NeuralSentiment:
    """Loads the trained network once and serves predictions with attention weights."""

    def __init__(self):
        if not WEIGHTS_PATH.exists():
            raise FileNotFoundError("Neural network not trained yet. Run: python train_models.py")
        self.meta = json.loads(META_PATH.read_text())
        self.vocab = Vocabulary(self.meta["vocab"])
        self.model = BiLSTMAttention(len(self.vocab))
        self.model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
        self.model.eval()

    def predict(self, text: str) -> dict:
        tokens = clip(simple_tokenise(text))
        if not tokens:
            raise ValueError("No words found in input.")
        x = torch.tensor([self.vocab.encode(tokens)])
        with torch.no_grad():
            logit, weights = self.model(x)
        p = float(torch.sigmoid(logit)[0])
        w = weights[0].tolist()
        top = sorted(zip(tokens, w), key=lambda t: t[1], reverse=True)
        seen, top_words = set(), []
        for tok, wt in top:
            if tok not in seen and tok.isalpha():
                seen.add(tok)
                top_words.append((tok, round(wt, 4)))
            if len(top_words) == 10:
                break
        return {
            "label": "Positive" if p >= 0.5 else "Negative",
            "p_positive": p,
            "confidence": max(p, 1 - p),
            "tokens": tokens,
            "attention": w,
            "top_words": top_words,
        }
