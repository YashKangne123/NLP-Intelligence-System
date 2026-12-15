"""Module 3: Named Entity Recognition (BERT-NER + Date/Money Pattern Extraction)."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd
import streamlit as st

from utils.model_loader import load_ner_pipeline
from utils.visualization import NER_COLORS, plot_ner_distribution, render_ner_html

LABEL_MEANINGS: dict[str, str] = {
    "PER": "Person",
    "ORG": "Organization",
    "LOC": "Location",
    "MISC": "Miscellaneous",
    "DATE": "Date / Time",
    "MONEY": "Monetary Value",
}

DATE_PATTERN = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}|"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)
MONEY_PATTERN = re.compile(
    r"(?:[$₹€£]\s?\d+(?:[.,]\d+)*(?:\s?(?:million|billion|thousand|crore|lakh))?|\b\d+(?:[.,]\d+)*\s?(?:USD|INR|EUR|GBP)\b)",
    re.IGNORECASE,
)


class NERExtractor:
    """Extract named entities using pretrained BERT-NER plus Date/Money rules."""

    def __init__(self) -> None:
        self.ner_pipeline = load_ner_pipeline()

    @staticmethod
    def _clean_text_for_ner(text: str) -> str:
        """Fix broken PDF hyphenation and collapse messy whitespace while preserving sentences."""
        cleaned = re.sub(r"-\s*\n\s*", "", text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def extract(self, text: str, min_confidence: float = 0.72) -> tuple[str, list[dict[str, Any]]]:
        """Extract clean, merged entities and return (normalized_text, entities)."""
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        snippet = self._clean_text_for_ner(text)[:3000]
        raw_entities = self.ner_pipeline(snippet)

        merged: list[dict[str, Any]] = []
        for ent in raw_entities:
            start, end = int(ent["start"]), int(ent["end"])
            score = float(ent["score"])
            label = str(ent["entity_group"])
            word = snippet[start:end].strip()

            # Skip subword fragments or low-confidence noise
            if score < min_confidence:
                continue
            if len(word) <= 1 or word.startswith("##"):
                continue
            if len(word) == 2 and not word.isupper():
                continue

            # Merge adjacent spans with the same label separated by a single space
            if (
                merged
                and merged[-1]["Label"] == label
                and start - merged[-1]["end"] <= 2
                and snippet[merged[-1]["end"] : start].strip() == ""
            ):
                prev = merged[-1]
                prev["end"] = end
                prev["Entity"] = snippet[prev["start"] : end].strip()
                prev["Confidence"] = round((prev["Confidence"] + score) / 2, 4)
            else:
                merged.append({
                    "Entity": word,
                    "Label": label,
                    "Category": LABEL_MEANINGS.get(label, label),
                    "Confidence": round(score, 4),
                    "start": start,
                    "end": end,
                })

        occupied_spans = [(e["start"], e["end"]) for e in merged]

        def _overlaps(s: int, e: int) -> bool:
            return any(not (e <= os_s or s >= os_e) for os_s, os_e in occupied_spans)

        for label, pattern in [("MONEY", MONEY_PATTERN), ("DATE", DATE_PATTERN)]:
            for match in pattern.finditer(snippet):
                s, e = match.span()
                if not _overlaps(s, e):
                    merged.append({
                        "Entity": match.group(0),
                        "Label": label,
                        "Category": LABEL_MEANINGS[label],
                        "Confidence": 1.0,
                        "start": s,
                        "end": e,
                    })
                    occupied_spans.append((s, e))

        merged.sort(key=lambda x: x["start"])
        return snippet, merged


SAMPLE_NER_TEXT = (
    "On December 14, 2026, Sundar Pichai announced that Google DeepMind will invest $50 million "
    "in a new AI research lab in Mumbai and London. Researchers from CDAC Kharghar and IIT Bombay "
    "are collaborating on PyTorch and Hugging Face Transformers."
)


def render_ner_page() -> None:
    """Render Module 3 Streamlit dashboard."""
    st.header("3️⃣ Module 3: Named Entity Recognition (NER)")
    st.caption(
        "Model: `dslim/bert-base-NER` + Date/Money pattern recognition • "
        "Identifies Persons, Organizations, Locations, Dates, Money, and Misc entities."
    )

    user_text = st.text_area("Enter text to extract named entities:", value=SAMPLE_NER_TEXT, height=150)

    if st.button("🏷️ Extract Named Entities", type="primary"):
        if not user_text.strip():
            st.warning("Please enter some text first.")
            return

        try:
            with st.spinner("Running BERT-NER token classification..."):
                extractor = NERExtractor()
                norm_text, entities = extractor.extract(user_text)

            legend_html = " ".join(
                f"<span style='background:{color}22; border:1px solid {color}; color:{color}; "
                f"border-radius:6px; padding:3px 9px; margin-right:6px; font-size:12px; font-weight:700;'>"
                f"{lbl} ({LABEL_MEANINGS.get(lbl, lbl)})</span>"
                for lbl, color in NER_COLORS.items()
            )
            st.markdown(legend_html, unsafe_allow_html=True)
            st.write("")

            st.subheader("🔎 Highlighted Entities in Context")
            st.markdown(render_ner_html(norm_text, entities), unsafe_allow_html=True)
            st.write("")

            if not entities:
                st.info("No high-confidence named entities were detected in this text.")
                return

            df = pd.DataFrame(entities)
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Entities", len(df))
            m2.metric("Unique Entities", df["Entity"].nunique())
            m3.metric("Entity Categories", df["Label"].nunique())

            col_tbl, col_chart = st.columns([1.15, 1])
            with col_tbl:
                st.subheader("📋 Extracted Entities")
                st.dataframe(df[["Entity", "Label", "Category", "Confidence"]], use_container_width=True)
            with col_chart:
                st.subheader("📊 Category Breakdown")
                st.pyplot(plot_ner_distribution(df), use_container_width=True)
        except Exception as exc:
            st.error(f"Could not run NER model: {exc}")
