"""Module 4: Abstractive Text Summarization using DistilBART + PyTorch."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import streamlit as st
import torch

from utils.model_loader import load_summarizer_model
from utils.visualization import HUD_BG, _style_ax


class TextSummarizer:
    """Seq2Seq Abstractive Summarizer powered by sshleifer/distilbart-cnn-12-6."""

    def __init__(self) -> None:
        self.tokenizer, self.model, self.device = load_summarizer_model()

    def summarize(
        self,
        text: str,
        min_length: int = 30,
        max_length: int = 120,
        num_beams: int = 4,
    ) -> dict[str, Any]:
        """Generate a concise abstractive summary and compute length reduction stats."""
        cleaned = " ".join(text.split())
        if not cleaned:
            raise ValueError("Input text cannot be empty.")
        if len(cleaned.split()) < 15:
            raise ValueError("Please enter at least 15 words for meaningful summarization.")

        inputs = self.tokenizer(
            cleaned,
            max_length=1024,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        with torch.no_grad():
            summary_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_beams=num_beams,
                min_length=min_length,
                max_length=max(max_length, min_length + 10),
                length_penalty=2.0,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )

        summary_text = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True).strip()

        orig_words = len(cleaned.split())
        sum_words = len(summary_text.split())
        orig_chars = len(cleaned)
        sum_chars = len(summary_text)
        reduction_pct = round((1 - (sum_words / max(orig_words, 1))) * 100, 1)

        return {
            "original_text": cleaned,
            "summary": summary_text,
            "orig_words": orig_words,
            "sum_words": sum_words,
            "orig_chars": orig_chars,
            "sum_chars": sum_chars,
            "reduction_pct": reduction_pct,
        }


SAMPLE_LONG_TEXT = (
    "Natural Language Processing (NLP) is a core branch of Artificial Intelligence that enables computers "
    "to read, understand, and generate human language. In the early days of NLP, engineers relied heavily "
    "on hand-crafted grammar rules, regular expressions, and statistical frequency methods such as Bag of Words "
    "and TF-IDF. While useful for basic spam filtering and keyword search, those approaches could not capture "
    "word order or deeper semantic meaning. The introduction of dense word embeddings like Word2Vec and "
    "sequential neural networks such as RNNs, LSTMs, and GRUs allowed models to learn context over short "
    "sequences, though they still struggled with very long documents. In 2017, the Transformer architecture "
    "revolutionized the field by replacing recurrence with self-attention, letting models weigh relationships "
    "between all words in parallel. This breakthrough led to pretrained encoders like BERT for understanding "
    "tasks, sequence-to-sequence models like BART for summarization, and autoregressive decoders like GPT for "
    "fluent text generation. Today, modern NLP systems combine these models into unified pipelines for "
    "sentiment analysis, entity extraction, semantic search, and document question answering."
)


def _plot_length_comparison(orig_words: int, sum_words: int):
    """Plot Original vs Summary word count in futuristic dark-HUD style."""
    fig, ax = plt.subplots(figsize=(6.5, 3.0), facecolor=HUD_BG)
    labels = ["Original Text", "Generated Summary"]
    values = [orig_words, sum_words]
    colors = ["#38bdf8", "#00f5d4"]

    ax.barh(labels, values, color=colors, height=0.5, edgecolor=HUD_BG)
    ax.invert_yaxis()
    _style_ax(ax)
    ax.set_title("TEXT LENGTH REDUCTION (WORDS)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Word Count")
    for idx, val in enumerate(values):
        ax.text(val + max(values) * 0.02, idx, str(val), va="center", color="#00f5d4", fontweight="bold")
    ax.set_xlim(0, max(values) * 1.18)
    plt.tight_layout()
    return fig


def render_summarization_page() -> None:
    """Render Module 4 Streamlit dashboard."""
    st.header("4️⃣ Module 4: Text Summarization (DistilBART)")
    st.caption(
        "Model: `sshleifer/distilbart-cnn-12-6` • "
        "Generates concise abstractive summaries with controllable length."
    )

    user_text = st.text_area("Enter long text or article to summarize:", value=SAMPLE_LONG_TEXT, height=190)

    c1, c2 = st.columns(2)
    min_len = c1.slider("Minimum Summary Length (tokens)", min_value=15, max_value=80, value=30, step=5)
    max_len = c2.slider("Maximum Summary Length (tokens)", min_value=50, max_value=220, value=110, step=10)

    if st.button("📝 Generate Summary", type="primary"):
        if not user_text.strip():
            st.warning("Please enter some text to summarize.")
            return

        try:
            with st.spinner("Generating abstractive summary with DistilBART..."):
                summarizer = TextSummarizer()
                res = summarizer.summarize(user_text, min_length=min_len, max_length=max_len)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Original Words", res["orig_words"])
            m2.metric("Summary Words", res["sum_words"])
            m3.metric("Word Reduction", f"{res['reduction_pct']}%")
            m4.metric("Summary Chars", f"{res['sum_chars']} / {res['orig_chars']}")

            col_orig, col_sum = st.columns(2)
            with col_orig:
                st.subheader("📄 Original Text")
                st.info(res["original_text"])
            with col_sum:
                st.subheader("✨ Generated Summary")
                st.success(res["summary"])

            st.pyplot(_plot_length_comparison(res["orig_words"], res["sum_words"]), use_container_width=True)
        except ValueError as ve:
            st.warning(str(ve))
        except Exception as exc:
            st.error(f"Summarization failed: {exc}")
