"""
train_models.py - trains both machine-learning models and writes evaluation charts.

Usage (from a terminal, no IDE needed):
    python train_models.py

Outputs:
    models/tfidf_logreg.joblib      classical ML sentiment model
    models/bilstm_attention.pt      neural network weights
    models/bilstm_meta.json         vocabulary, training history and test metrics
    reports/training_curves.png     loss and accuracy per epoch
    reports/confusion_matrix.png    neural network test-set confusion matrix
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from toolkit import neural_net, sentiment

REPORT_DIR = Path(__file__).resolve().parent / "reports"


def plot_history(history: dict, path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(history["epoch"], history["train_loss"], "o-", label="Training")
    ax1.plot(history["epoch"], history["val_loss"], "s-", label="Validation")
    ax1.set_title("Loss per epoch"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("Binary cross-entropy"); ax1.legend()
    ax2.plot(history["epoch"], history["train_acc"], "o-", label="Training")
    ax2.plot(history["epoch"], history["val_acc"], "s-", label="Validation")
    ax2.set_title("Accuracy per epoch"); ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.legend()
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.suptitle("BiLSTM + Attention sentiment network - training history")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm: list[list[int]], path: Path, title: str):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i][j] > max(map(max, cm)) / 2 else "black")
    ax.set_xticks([0, 1], ["Negative", "Positive"]); ax.set_yticks([0, 1], ["Negative", "Positive"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    REPORT_DIR.mkdir(exist_ok=True)

    print("=" * 70)
    print("1) Classical ML: TF-IDF + Logistic Regression")
    print("=" * 70)
    classical = sentiment.train_classical()
    print(f"Test accuracy: {classical['accuracy']:.3f}")
    print(classical["report"])

    print("=" * 70)
    print("2) Deep learning: BiLSTM + Attention (PyTorch)")
    print("=" * 70)
    meta = neural_net.train()
    print(meta["report"])

    plot_history(meta["history"], REPORT_DIR / "training_curves.png")
    plot_confusion(meta["confusion_matrix"], REPORT_DIR / "confusion_matrix.png", "Neural network - test set")
    plot_confusion(classical["confusion_matrix"], REPORT_DIR / "confusion_matrix_classical.png", "TF-IDF + LogReg - test set")

    print("=" * 70)
    print(f"Classical model test accuracy : {classical['accuracy']:.3f}")
    print(f"Neural network test accuracy  : {meta['test_accuracy']:.3f}")
    print(f"Charts saved to {REPORT_DIR}")


if __name__ == "__main__":
    main()
