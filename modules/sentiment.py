"""Module 2: Sentiment Analysis using Fine-Tuned DistilBERT + PyTorch."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
import torch

from utils.model_loader import load_sentiment_model
from utils.visualization import plot_sentiment_distribution


class SentimentAnalyzer:
    """PyTorch + Hugging Face DistilBERT sentiment classifier."""

    def __init__(self) -> None:
        self.tokenizer, self.model, self.device = load_sentiment_model()

    def predict_batch(self, texts: list[str], batch_size: int = 16) -> list[dict[str, Any]]:
        """Predict sentiment and confidence scores for a list of texts."""
        cleaned_texts = [str(t).strip() for t in texts if str(t).strip()]
        if not cleaned_texts:
            raise ValueError("No valid non-empty text provided.")

        results: list[dict[str, Any]] = []
        for i in range(0, len(cleaned_texts), batch_size):
            batch = cleaned_texts[i : i + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)

            logits = outputs.logits.cpu()
            probs = torch.softmax(logits, dim=-1)
            pred_ids = torch.argmax(probs, dim=-1)

            for idx, text in enumerate(batch):
                label_id = int(pred_ids[idx].item())
                label = self.model.config.id2label[label_id]
                confidence = float(probs[idx, label_id].item())
                results.append({
                    "Text": text,
                    "Sentiment": label,
                    "Confidence": round(confidence, 4),
                    "Negative_Prob": round(float(probs[idx, 0].item()), 4),
                    "Positive_Prob": round(float(probs[idx, 1].item()), 4),
                })
        return results


SAMPLE_SENTENCES = (
    "This movie is absolutely amazing and inspiring!\n"
    "The service was slow and the food was disappointing.\n"
    "I really enjoyed learning Transformers with PyTorch.\n"
    "The battery drains way too fast after the update."
)


def render_sentiment_page() -> None:
    """Render Module 2 Streamlit dashboard."""
    st.header("2️⃣ Module 2: Sentiment Analysis (Fine-Tuned DistilBERT)")
    st.caption(
        "Model: `distilbert/distilbert-base-uncased-finetuned-sst-2-english` • "
        "Note: Confidence scores represent model softmax probabilities, not guaranteed correctness."
    )

    tab_text, tab_csv = st.tabs(["📝 Single & Multi-Sentence Analysis", "📂 CSV Batch Analysis"])

    with tab_text:
        user_input = st.text_area(
            "Enter one or more sentences (one sentence per line):",
            value=SAMPLE_SENTENCES,
            height=150,
        )
        if st.button("🔍 Analyze Sentiment", type="primary", key="btn_sent_text"):
            lines = [line.strip() for line in user_input.splitlines() if line.strip()]
            if not lines:
                st.warning("Please enter at least one sentence.")
            else:
                try:
                    with st.spinner("Running DistilBERT inference..."):
                        analyzer = SentimentAnalyzer()
                        preds = analyzer.predict_batch(lines)

                    df = pd.DataFrame(preds)
                    pos_count = int((df["Sentiment"] == "POSITIVE").sum())
                    neg_count = int((df["Sentiment"] == "NEGATIVE").sum())

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Total Sentences", len(df))
                    c2.metric("Positive 😊", pos_count)
                    c3.metric("Negative 😞", neg_count)

                    if len(df) == 1:
                        row = df.iloc[0]
                        if row["Sentiment"] == "POSITIVE":
                            st.success(f"**POSITIVE** — Confidence: `{row['Confidence'] * 100:.2f}%`")
                        else:
                            st.error(f"**NEGATIVE** — Confidence: `{row['Confidence'] * 100:.2f}%`")
                    else:
                        st.pyplot(plot_sentiment_distribution(df))

                    st.subheader("Detailed Predictions")
                    st.dataframe(df, use_container_width=True)
                except Exception as exc:
                    st.error(f"Could not run sentiment model: {exc}")

    with tab_csv:
        uploaded_csv = st.file_uploader("Upload a CSV file", type=["csv"], key="sent_csv")
        if uploaded_csv is not None:
            try:
                raw_df = pd.read_csv(uploaded_csv)
            except Exception as exc:
                st.error(f"Invalid CSV file: {exc}")
                return

            if raw_df.empty:
                st.warning("The uploaded CSV file is empty.")
                return

            st.write("Preview of uploaded data:")
            st.dataframe(raw_df.head(5), use_container_width=True)

            text_cols = list(raw_df.columns)
            target_col = st.selectbox("Select the column containing text:", text_cols)

            if st.button("🚀 Analyze CSV Column", type="primary", key="btn_sent_csv"):
                texts = raw_df[target_col].dropna().astype(str).tolist()
                if not texts:
                    st.warning("Selected column has no valid text rows.")
                    return

                try:
                    with st.spinner(f"Analyzing {len(texts)} rows with DistilBERT..."):
                        analyzer = SentimentAnalyzer()
                        preds = analyzer.predict_batch(texts)

                    res_df = pd.DataFrame(preds)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Rows Analyzed", len(res_df))
                    c2.metric("Positive 😊", int((res_df["Sentiment"] == "POSITIVE").sum()))
                    c3.metric("Negative 😞", int((res_df["Sentiment"] == "NEGATIVE").sum()))

                    st.pyplot(plot_sentiment_distribution(res_df))
                    st.dataframe(res_df, use_container_width=True)

                    csv_bytes = res_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download Sentiment Results CSV",
                        data=csv_bytes,
                        file_name="sentiment_results.csv",
                        mime="text/csv",
                    )
                except Exception as exc:
                    st.error(f"CSV sentiment analysis failed: {exc}")
