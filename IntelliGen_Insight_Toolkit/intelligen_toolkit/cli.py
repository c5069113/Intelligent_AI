"""
cli.py - command-line interface for IntelliGen Insight (runs without any IDE).

Examples:
    python cli.py nlp "Apple opened a new office in London. Staff were delighted."
    python cli.py sentiment "The delivery was late but the support team was brilliant."
    python cli.py explain "An awful, boring film with a wasted cast."
    python cli.py transformer "My parcel from Amazon never arrived and nobody replied."
    python cli.py batch data/sample_reviews.csv --column review --out reports/scored.csv
    python cli.py train
    python cli.py nlp --file some_article.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

LINE = "-" * 72


def read_input(args) -> str:
    if getattr(args, "file", None):
        return Path(args.file).read_text(encoding="utf-8")
    if args.text:
        return " ".join(args.text)
    if not sys.stdin.isatty():
        return sys.stdin.read()
    sys.exit("No input text. Pass text in quotes, use --file, or pipe text in.")


def bar(value: float, width: int = 30) -> str:
    """Simple text bar for values in 0..1."""
    filled = int(round(max(0.0, min(1.0, value)) * width))
    return "#" * filled + "." * (width - filled)


# ------------------------------------------------------------------ commands
def cmd_nlp(args):
    from toolkit import nlp_engine

    r = nlp_engine.analyse(read_input(args), top_n=args.top, summary_sentences=args.summary)
    print(LINE, "\nTEXT STATISTICS\n" + LINE)
    for k, v in r.stats.items():
        print(f"  {k.replace('_', ' ').title():<24}{v}")
    print(LINE, "\nKEYWORDS (after stop-word removal + lemmatisation)\n" + LINE)
    for word, count in r.keywords:
        print(f"  {word:<20}{count}")
    print(LINE, "\nNAMED ENTITIES\n" + LINE)
    for name, label in r.entities or [("(none found)", "")]:
        print(f"  {name:<30}{label}")
    print(LINE, "\nPART-OF-SPEECH TAGS (first 15 tokens)\n" + LINE)
    for tok, tag in r.pos_tags[:15]:
        print(f"  {tok:<18}{tag:<6}{nlp_engine.POS_NAMES.get(tag, '')}")
    print(LINE, "\nEXTRACTIVE SUMMARY\n" + LINE)
    for s in r.summary:
        print("  *", s)


def cmd_sentiment(args):
    from toolkit import sentiment

    text = read_input(args)
    v = sentiment.vader_sentiment(text)
    print(LINE, "\nSENTIMENT - MODEL COMPARISON\n" + LINE)
    print(f"  {'VADER (lexicon)':<28}{v.label:<10} compound = {v.score:+.3f}")
    try:
        c = sentiment.classical_sentiment(text)
        print(f"  {'TF-IDF + LogReg (ML)':<28}{c.label:<10} P(positive) = {c.score:.3f}")
    except FileNotFoundError as e:
        print("  TF-IDF + LogReg:", e)
    try:
        from toolkit.neural_net import NeuralSentiment
        n = NeuralSentiment().predict(text)
        print(f"  {'BiLSTM + Attention (DL)':<28}{n['label']:<10} P(positive) = {n['p_positive']:.3f}")
    except FileNotFoundError as e:
        print("  Neural network:", e)

    print(LINE, "\nSENTENCE-LEVEL SENTIMENT (VADER)\n" + LINE)
    for row in sentiment.sentence_sentiment(text):
        print(f"  [{row['label']:<8} {row['compound']:+.2f}] {row['sentence']}")


def cmd_explain(args):
    from toolkit.neural_net import NeuralSentiment

    res = NeuralSentiment().predict(read_input(args))
    print(LINE, f"\nNEURAL NETWORK: {res['label']} (confidence {res['confidence']:.1%})\n" + LINE)
    print("  Words the attention layer focused on most:")
    top = res["top_words"][0][1] if res["top_words"] else 1
    for word, w in res["top_words"]:
        print(f"  {word:<16}{bar(w / top, 25)} {w:.3f}")


def cmd_transformer(args):
    from toolkit import transformer_engine as te

    ok, msg = te.available()
    if not ok:
        sys.exit(msg)
    text = read_input(args)
    topics = [t.strip() for t in args.topics.split(",")] if args.topics else None
    print("Loading transformer models (first run downloads them - this can take a few minutes)...")
    r = te.analyse(text, topics)
    print(LINE, "\nTRANSFORMER SENTIMENT\n" + LINE)
    print(f"  {r['sentiment']['label']} (confidence {r['sentiment']['confidence']:.1%})")
    print(LINE, "\nEMOTIONS\n" + LINE)
    for label, score in r["emotions"]:
        print(f"  {label:<12}{bar(score)} {score:.1%}")
    print(LINE, "\nZERO-SHOT TOPICS\n" + LINE)
    for label, score in r["topics"]:
        print(f"  {label:<20}{bar(score)} {score:.1%}")
    print(LINE, "\nENTITIES\n" + LINE)
    for e in r["entities"] or [{"entity": "(none)", "type": "", "score": ""}]:
        print(f"  {e['entity']:<25}{e['type']:<6}{e['score']}")


def cmd_batch(args):
    import pandas as pd

    from toolkit import sentiment

    df = pd.read_csv(args.csv)
    if args.column not in df.columns:
        sys.exit(f"Column '{args.column}' not found. Columns: {list(df.columns)}")
    texts = df[args.column].fillna("").astype(str)
    vader = [sentiment.vader_sentiment(t) for t in texts]
    df["vader_label"] = [v.label for v in vader]
    df["vader_compound"] = [round(v.score, 3) for v in vader]
    try:
        df["ml_p_positive"] = [round(sentiment.classical_sentiment(t).score, 3) for t in texts]
    except FileNotFoundError:
        pass
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    counts = df["vader_label"].value_counts()
    print(LINE, f"\nBATCH RESULTS - {len(df)} texts\n" + LINE)
    for label in ("Positive", "Neutral", "Negative"):
        n = int(counts.get(label, 0))
        print(f"  {label:<10}{bar(n / len(df))} {n:3d} ({n / len(df):.0%})")
    print(f"  Mean compound score: {df['vader_compound'].mean():+.3f}")
    print(f"\n  Most negative:  {df.loc[df['vader_compound'].idxmin(), args.column][:90]}")
    print(f"  Most positive:  {df.loc[df['vader_compound'].idxmax(), args.column][:90]}")
    print(f"\nScored file written to {out}")


def cmd_train(_args):
    import train_models
    train_models.main()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="IntelliGen Insight - NLP, sentiment and deep-learning toolkit")
    sub = p.add_subparsers(dest="command", required=True)

    def text_cmd(name, help_, func):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("text", nargs="*", help="text to analyse (in quotes)")
        sp.add_argument("--file", help="read text from a file instead")
        sp.set_defaults(func=func)
        return sp

    sp = text_cmd("nlp", "tokens, POS, entities, keywords, summary", cmd_nlp)
    sp.add_argument("--top", type=int, default=10, help="number of keywords")
    sp.add_argument("--summary", type=int, default=2, help="sentences in summary")
    text_cmd("sentiment", "compare three sentiment models", cmd_sentiment)
    text_cmd("explain", "neural network prediction with attention weights", cmd_explain)
    sp = text_cmd("transformer", "advanced: transformer sentiment/emotion/topics/NER", cmd_transformer)
    sp.add_argument("--topics", help="comma-separated topic labels for zero-shot classification")

    sp = sub.add_parser("batch", help="score every row of a CSV file")
    sp.add_argument("csv")
    sp.add_argument("--column", default="review")
    sp.add_argument("--out", default="reports/scored_reviews.csv")
    sp.set_defaults(func=cmd_batch)

    sub.add_parser("train", help="train the ML and neural network models").set_defaults(func=cmd_train)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
