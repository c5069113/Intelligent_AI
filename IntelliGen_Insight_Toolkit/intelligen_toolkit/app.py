"""
app.py - IntelliGen Insight web application (Streamlit).

Run from a terminal:
    streamlit run app.py
then open http://localhost:8501 in a browser.
"""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from toolkit import nlp_engine, sentiment
from toolkit import transformer_engine as te

ROOT = Path(__file__).resolve().parent
COLOURS = {"Positive": "#2e9d5b", "Neutral": "#9aa0a6", "Negative": "#d64545"}

st.set_page_config(page_title="IntelliGen Insight", page_icon="🧠", layout="wide")


@st.cache_resource
def load_neural():
    from toolkit.neural_net import NeuralSentiment
    return NeuralSentiment()


def models_ready() -> bool:
    return (ROOT / "models" / "bilstm_attention.pt").exists() and (ROOT / "models" / "tfidf_logreg.joblib").exists()


def label_badge(label: str) -> str:
    return f"<span style='background:{COLOURS.get(label, '#666')};color:white;padding:3px 10px;border-radius:12px;font-weight:600'>{label}</span>"


EXAMPLE = ("I ordered a laptop from TechWorld in Manchester last Tuesday. The delivery was two days late and "
           "the box was slightly damaged, which was disappointing. However, Priya from customer service was "
           "brilliant: she arranged a replacement immediately and kept me updated by email. The laptop itself "
           "is fast and the battery life is excellent. I would buy from them again.")

# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🧠 IntelliGen Insight")
    st.caption("Customer feedback intelligence toolkit")
    st.markdown("""
**Components**
1. Natural Language Processing (NLTK)
2. Sentiment analysis (VADER + ML)
3. Neural network (PyTorch BiLSTM + attention)
4. **Advanced:** pre-trained Transformers
5. Batch feedback dashboard
""")
    if not models_ready():
        st.warning("Models not trained yet. Run `python train_models.py` in a terminal.")
    else:
        st.success("Trained models loaded")

tabs = st.tabs(["📝 NLP analysis", "😊 Sentiment", "🧬 Neural network", "🚀 Transformers (advanced)", "📊 Batch dashboard"])

# =============================================================== 1. NLP
with tabs[0]:
    st.header("Natural Language Processing")
    st.write("Tokenisation, stop-word removal, lemmatisation, part-of-speech tagging, "
             "named entity recognition, keyword extraction and extractive summarisation.")
    text = st.text_area("Text to analyse", EXAMPLE, height=150, key="nlp_text")
    c1, c2 = st.columns(2)
    top_n = c1.slider("Number of keywords", 5, 20, 10)
    n_sum = c2.slider("Sentences in summary", 1, 5, 2)
    if st.button("Analyse text", type="primary", key="nlp_btn") and text.strip():
        r = nlp_engine.analyse(text, top_n, n_sum)
        m = st.columns(5)
        m[0].metric("Sentences", r.stats["sentences"])
        m[1].metric("Words", r.stats["words"])
        m[2].metric("Unique words", r.stats["unique_words"])
        m[3].metric("Lexical diversity", r.stats["lexical_diversity"])
        m[4].metric("Flesch reading ease", r.stats["flesch_reading_ease"])

        st.subheader("Summary")
        for s in r.summary:
            st.markdown(f"> {s}")

        a, b = st.columns(2)
        with a:
            st.subheader("Keywords")
            kw = pd.DataFrame(r.keywords, columns=["keyword", "count"])
            st.plotly_chart(px.bar(kw, x="count", y="keyword", orientation="h", height=350)
                            .update_layout(yaxis={"categoryorder": "total ascending"}, margin=dict(l=0, r=0, t=10, b=0)),
                            use_container_width=True)
        with b:
            st.subheader("Word classes")
            dist = nlp_engine.pos_distribution(r.pos_tags)
            st.plotly_chart(px.pie(names=list(dist), values=list(dist.values()), height=350, hole=0.4)
                            .update_layout(margin=dict(l=0, r=0, t=10, b=0)), use_container_width=True)

        a, b = st.columns(2)
        with a:
            st.subheader("Named entities")
            st.dataframe(pd.DataFrame(r.entities, columns=["entity", "type"]), use_container_width=True, hide_index=True)
        with b:
            st.subheader("POS tags")
            st.dataframe(pd.DataFrame([(t, g, nlp_engine.POS_NAMES.get(g, "")) for t, g in r.pos_tags],
                                      columns=["token", "tag", "meaning"]), use_container_width=True, height=250, hide_index=True)

# =============================================================== 2. Sentiment
with tabs[1]:
    st.header("Sentiment analysis")
    st.write("Compares a rule-based lexicon model (VADER), a classical machine-learning model "
             "(TF-IDF + logistic regression) and the deep-learning model.")
    text = st.text_area("Text", "The delivery was late. However, the support team was brilliant and fixed everything quickly.",
                        height=110, key="sent_text")
    if st.button("Analyse sentiment", type="primary", key="sent_btn") and text.strip():
        v = sentiment.vader_sentiment(text)
        cols = st.columns(3)
        cols[0].markdown(f"**VADER (lexicon)**<br>{label_badge(v.label)}<br>compound score {v.score:+.3f}", unsafe_allow_html=True)
        if models_ready():
            c = sentiment.classical_sentiment(text)
            n = load_neural().predict(text)
            cols[1].markdown(f"**TF-IDF + LogReg (ML)**<br>{label_badge(c.label)}<br>P(positive) {c.score:.3f}", unsafe_allow_html=True)
            cols[2].markdown(f"**BiLSTM + attention (DL)**<br>{label_badge(n['label'])}<br>P(positive) {n['p_positive']:.3f}", unsafe_allow_html=True)

        st.subheader("Sentence by sentence")
        rows = pd.DataFrame(sentiment.sentence_sentiment(text))
        rows["#"] = [f"S{i}" for i in range(1, len(rows) + 1)]
        fig = px.bar(rows, x="#", y="compound", color="label", color_discrete_map=COLOURS,
                     hover_data=["sentence"], range_y=[-1, 1], height=300)
        st.plotly_chart(fig.update_layout(margin=dict(l=0, r=0, t=10, b=0)), use_container_width=True)
        st.dataframe(rows[["#", "sentence", "label", "compound"]], use_container_width=True, hide_index=True)

        st.subheader("VADER score breakdown")
        st.json({k: round(val, 3) for k, val in v.detail.items()})

    if models_ready():
        with st.expander("What has the ML model learned? (most influential words)"):
            feats = sentiment.top_features(12)
            a, b = st.columns(2)
            a.dataframe(pd.DataFrame(feats["Positive"], columns=["positive word", "weight"]), hide_index=True)
            b.dataframe(pd.DataFrame(feats["Negative"], columns=["negative word", "weight"]), hide_index=True)

# =============================================================== 3. Neural net
with tabs[2]:
    st.header("Deep learning: BiLSTM with attention")
    st.markdown("`Embedding(100) → Bidirectional LSTM(2×64) → Attention → Dropout → Dense(1) → Sigmoid`  "
                "— trained from scratch in PyTorch on 1,400 film reviews.")
    if not models_ready():
        st.info("Train the network first: `python train_models.py`")
    else:
        net = load_neural()
        meta = net.meta
        m = st.columns(4)
        m[0].metric("Test accuracy", f"{meta['test_accuracy']:.1%}")
        m[1].metric("Parameters", f"{meta['parameters']:,}")
        m[2].metric("Vocabulary", f"{len(meta['vocab']):,}")
        m[3].metric("Training time", f"{meta['training_seconds']} s")

        text = st.text_area("Review to classify",
                            "An awful, boring film. The plot was predictable and the acting was wooden, a complete waste of a talented cast.",
                            height=100, key="nn_text")
        if st.button("Predict", type="primary", key="nn_btn") and text.strip():
            res = net.predict(text)
            st.markdown(f"Prediction: {label_badge(res['label'])} &nbsp; confidence **{res['confidence']:.1%}**", unsafe_allow_html=True)
            st.markdown("**Attention map** – darker words had more influence on the decision:")
            top = max(res["attention"]) or 1
            spans = "".join(
                f"<span style='background:rgba(255,140,0,{w / top:.2f});padding:2px 3px;margin:1px;border-radius:3px'>{html.escape(t)}</span> "
                for t, w in zip(res["tokens"], res["attention"]))
            st.markdown(f"<div style='line-height:2.1;font-size:1.05em'>{spans}</div>", unsafe_allow_html=True)

        h = pd.DataFrame(meta["history"])
        a, b = st.columns(2)
        a.plotly_chart(px.line(h, x="epoch", y=["train_loss", "val_loss"], markers=True, title="Loss per epoch", height=320),
                       use_container_width=True)
        b.plotly_chart(px.line(h, x="epoch", y=["train_acc", "val_acc"], markers=True, title="Accuracy per epoch", height=320),
                       use_container_width=True)
        a, b = st.columns([1, 1])
        cm = meta["confusion_matrix"]
        a.plotly_chart(px.imshow(cm, text_auto=True, x=["Neg", "Pos"], y=["Neg", "Pos"], color_continuous_scale="Blues",
                                 labels=dict(x="Predicted", y="Actual"), title="Confusion matrix (test set)", height=330),
                       use_container_width=True)
        b.text("Classification report (test set)\n\n" + meta["report"])

# =============================================================== 4. Transformers
with tabs[3]:
    st.header("Advanced: pre-trained Transformer models")
    st.write("Transfer learning with Hugging Face models: sentiment (DistilBERT), seven-way emotion detection "
             "(DistilRoBERTa), zero-shot topic classification (no training data needed) and transformer NER.")
    ok, msg = te.available()
    if not ok:
        st.error(msg)
    else:
        st.caption("First run downloads the models (about 1 GB in total) and can take a few minutes; later runs are fast.")
        text = st.text_area("Text", EXAMPLE, height=130, key="tf_text")
        topics = st.text_input("Candidate topics for zero-shot classification (comma separated)", ", ".join(te.DEFAULT_TOPICS))
        if st.button("Run transformers", type="primary", key="tf_btn") and text.strip():
            with st.spinner("Running transformer models..."):
                try:
                    r = te.analyse(text, [t.strip() for t in topics.split(",") if t.strip()])
                except Exception as exc:  # network down, model unavailable, etc.
                    st.error(f"Transformer models could not be loaded: {exc}")
                    st.stop()
            st.markdown(f"Sentiment: {label_badge(r['sentiment']['label'])} &nbsp; confidence **{r['sentiment']['confidence']:.1%}**",
                        unsafe_allow_html=True)
            a, b = st.columns(2)
            emo = pd.DataFrame(r["emotions"], columns=["emotion", "score"])
            a.plotly_chart(px.bar(emo, x="score", y="emotion", orientation="h", title="Emotions", height=330)
                           .update_layout(yaxis={"categoryorder": "total ascending"}), use_container_width=True)
            top = pd.DataFrame(r["topics"], columns=["topic", "score"])
            b.plotly_chart(px.bar(top, x="score", y="topic", orientation="h", title="Zero-shot topics", height=330, range_x=[0, 1])
                           .update_layout(yaxis={"categoryorder": "total ascending"}), use_container_width=True)
            st.subheader("Entities (transformer NER)")
            st.dataframe(pd.DataFrame(r["entities"]), use_container_width=True, hide_index=True)

# =============================================================== 5. Batch
with tabs[4]:
    st.header("Batch customer-feedback dashboard")
    st.write("Upload a CSV of customer comments to score them all at once, or use the sample file.")
    up = st.file_uploader("CSV file", type="csv")
    df = pd.read_csv(up) if up else pd.read_csv(ROOT / "data" / "sample_reviews.csv")
    text_cols = [c for c in df.columns if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object] or list(df.columns)
    col = st.selectbox("Column containing the text", text_cols, index=text_cols.index("review") if "review" in text_cols else 0)

    scores = [sentiment.vader_sentiment(str(t)) for t in df[col].fillna("")]
    df["sentiment"] = [s.label for s in scores]
    df["score"] = [round(s.score, 3) for s in scores]

    m = st.columns(4)
    m[0].metric("Comments", len(df))
    for i, lab in enumerate(("Positive", "Neutral", "Negative"), start=1):
        m[i].metric(lab, f"{(df['sentiment'] == lab).mean():.0%}")

    a, b = st.columns(2)
    counts = df["sentiment"].value_counts().reindex(["Positive", "Neutral", "Negative"]).fillna(0).reset_index()
    counts.columns = ["sentiment", "count"]
    a.plotly_chart(px.pie(counts, names="sentiment", values="count", color="sentiment", color_discrete_map=COLOURS,
                          hole=0.45, title="Sentiment share", height=340), use_container_width=True)
    group = next((c for c in df.columns if c in ("channel", "category", "source", "product")), None)
    if group:
        g = df.groupby([group, "sentiment"]).size().reset_index(name="count")
        b.plotly_chart(px.bar(g, x=group, y="count", color="sentiment", color_discrete_map=COLOURS,
                              title=f"Sentiment by {group}", height=340), use_container_width=True)
    else:
        b.plotly_chart(px.histogram(df, x="score", nbins=20, title="Score distribution", height=340), use_container_width=True)

    all_words = " ".join(df.loc[df["sentiment"] == "Negative", col].astype(str))
    if all_words.strip():
        neg_kw = nlp_engine.keywords(nlp_engine.normalise(nlp_engine.tokenise(all_words)[1]), 8)
        st.markdown("**Most common words in negative feedback:** " + ", ".join(f"`{w}` ({c})" for w, c in neg_kw))

    st.dataframe(df.sort_values("score"), use_container_width=True, hide_index=True)
    st.download_button("Download scored CSV", df.to_csv(index=False), "scored_feedback.csv", "text/csv")
