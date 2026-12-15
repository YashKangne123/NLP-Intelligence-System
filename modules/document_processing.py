"""Module 8: Unified Document Intelligence (TXT/PDF Extraction + Full NLP Pipeline)."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd
import streamlit as st
from pypdf import PdfReader

from modules.ner import NERExtractor
from modules.preprocessing import TextPreprocessor
from modules.question_answering import QuestionAnsweringSystem
from modules.sentiment import SentimentAnalyzer
from modules.summarization import TextSummarizer
from utils.visualization import (
    plot_frequency_chart,
    plot_ner_distribution,
    render_ner_html,
    render_qa_highlight,
)


class DocumentProcessor:
    """Extract metadata/text from TXT & PDF files and run unified NLP modules."""

    @staticmethod
    def extract_from_upload(uploaded_file: Any) -> dict[str, Any]:
        """Extract raw text and metadata from an uploaded TXT or PDF file."""
        if uploaded_file is None:
            raise ValueError("No file uploaded.")

        name = uploaded_file.name
        lower_name = name.lower()
        size_kb = round(len(uploaded_file.getvalue()) / 1024, 2)

        if lower_name.endswith(".pdf"):
            reader = PdfReader(uploaded_file)
            pages = [page.extract_text() or "" for page in reader.pages]
            raw = "\n".join(pages)
            # Fix PDF line-break hyphens and normalize messy whitespace
            raw = re.sub(r"-\s*\n\s*", "", raw)
            text = re.sub(r"\s+", " ", raw).strip()
            file_type = "PDF"
            page_count = len(reader.pages)
        elif lower_name.endswith(".txt"):
            text = uploaded_file.getvalue().decode("utf-8", errors="ignore").strip()
            file_type = "TXT"
            page_count = 1
        else:
            raise ValueError("Unsupported file format. Please upload a .txt or .pdf file.")

        if not text:
            raise ValueError("Could not extract any readable text from the uploaded file.")

        return {
            "filename": name,
            "file_type": file_type,
            "size_kb": size_kb,
            "page_count": page_count,
            "text": text,
        }


SAMPLE_DOC_TEXT = (
    "On December 14, 2026, Google DeepMind and OpenAI announced a joint open-source safety benchmark "
    "in London and San Francisco, backed by a $25 million research grant. Engineers at CDAC Kharghar "
    "are testing the benchmark using PyTorch and Hugging Face Transformers. The initiative aims to "
    "make document intelligence systems faster, more transparent, and accessible to students worldwide. "
    "Early evaluations show strong improvements in sentiment classification, named entity extraction, "
    "and automated summarization across long technical PDFs."
)


def _compute_document_tone(doc_text: str) -> dict[str, Any]:
    """Evaluate sentence-level sentiment across the document to avoid single-chunk bias."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", doc_text) if len(s.strip()) >= 25]
    if not sentences:
        sentences = [doc_text[:1500]]
    sample_sents = sentences[:20]

    preds = SentimentAnalyzer().predict_batch(sample_sents)
    avg_pos = sum(p["Positive_Prob"] for p in preds) / len(preds)
    pos_count = sum(1 for p in preds if p["Sentiment"] == "POSITIVE")
    neg_count = len(preds) - pos_count

    if avg_pos >= 0.65:
        tone = "POSITIVE"
        conf = avg_pos
    elif avg_pos <= 0.35:
        tone = "NEGATIVE"
        conf = 1.0 - avg_pos
    else:
        tone = "NEUTRAL / INFORMATIONAL"
        conf = 1.0 - abs(avg_pos - 0.5) * 2

    return {
        "tone": tone,
        "confidence": round(conf, 4),
        "pos_sentences": pos_count,
        "neg_sentences": neg_count,
        "sampled": len(preds),
    }


def render_document_intelligence_page() -> None:
    """Render Module 8 Streamlit dashboard."""
    st.header("8️⃣ Module 8: Document Intelligence (Unified Pipeline)")
    st.caption(
        "Upload a `.txt` or `.pdf` document (or use the built-in sample) to run "
        "Preprocessing, Sentiment, NER, Summarization, and Question Answering together."
    )

    uploaded_file = st.file_uploader("Upload a TXT or PDF document", type=["txt", "pdf"], key="doc_intel_upload")

    if uploaded_file is not None:
        try:
            doc_info = DocumentProcessor.extract_from_upload(uploaded_file)
            doc_text = doc_info["text"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("File Name", doc_info["filename"][:18])
            m2.metric("Format", doc_info["file_type"])
            m3.metric("Pages", doc_info["page_count"])
            m4.metric("Size", f"{doc_info['size_kb']} KB")
        except Exception as exc:
            st.error(f"Document extraction error: {exc}")
            return
    else:
        st.info("No file uploaded yet — using the built-in sample document below. Upload a `.txt` or `.pdf` anytime!")
        doc_text = SAMPLE_DOC_TEXT

    with st.expander("📄 View Extracted Document Text", expanded=False):
        st.text_area("Extracted Text", value=doc_text, height=180, disabled=True)

    if st.button("⚡ Run Full Document Intelligence", type="primary"):
        st.session_state["doc_intel_ran"] = True

    if st.session_state.get("doc_intel_ran"):
        # 1. Preprocessing
        st.subheader("1. Preprocessing & Statistics")
        prep = TextPreprocessor().process(doc_text)
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Characters", prep["char_count"])
        s2.metric("Words", prep["raw_word_count"])
        s3.metric("Sentences", prep["sentence_count"])
        s4.metric("Lexical Diversity", prep["lexical_diversity"])
        st.pyplot(plot_frequency_chart(prep["top_unigrams"][:8], "Top Cleaned Keywords", palette="crest"), use_container_width=True)

        # 2. Document Tone / Sentiment + 3. Summarization side-by-side
        col_sent, col_sum = st.columns(2)
        with col_sent:
            st.subheader("2. Document Sentiment & Tone")
            try:
                tone_res = _compute_document_tone(doc_text)
                if tone_res["tone"] == "POSITIVE":
                    st.success(f"**{tone_res['tone']}** — Score: `{tone_res['confidence'] * 100:.1f}%`")
                elif tone_res["tone"] == "NEGATIVE":
                    st.error(f"**{tone_res['tone']}** — Score: `{tone_res['confidence'] * 100:.1f}%`")
                else:
                    st.info(f"**{tone_res['tone']}** — Mixed/Technical Document")
                st.caption(
                    f"Analyzed {tone_res['sampled']} sentences: "
                    f"{tone_res['pos_sentences']} Positive • {tone_res['neg_sentences']} Negative"
                )
            except Exception as exc:
                st.error(f"Sentiment failed: {exc}")

        with col_sum:
            st.subheader("3. Document Summary")
            try:
                if prep["raw_word_count"] >= 15:
                    sum_res = TextSummarizer().summarize(doc_text, min_length=25, max_length=95)
                    st.info(sum_res["summary"])
                    st.caption(f"Reduced from {sum_res['orig_words']} to {sum_res['sum_words']} words ({sum_res['reduction_pct']}% reduction).")
                else:
                    st.info(doc_text)
            except Exception as exc:
                st.error(f"Summarization failed: {exc}")

        # 4. Named Entity Recognition
        st.subheader("4. Named Entity Recognition (NER)")
        try:
            norm_text, entities = NERExtractor().extract(doc_text)
            st.markdown(render_ner_html(norm_text, entities), unsafe_allow_html=True)
            if entities:
                ent_df = pd.DataFrame(entities)
                c_tbl, c_plt = st.columns([1.1, 1])
                with c_tbl:
                    st.dataframe(ent_df[["Entity", "Label", "Category", "Confidence"]], use_container_width=True)
                with c_plt:
                    st.pyplot(plot_ner_distribution(ent_df), use_container_width=True)
            else:
                st.info("No high-confidence named entities detected in the opening section.")
        except Exception as exc:
            st.error(f"NER failed: {exc}")

    # 5. Interactive Document Q&A
    st.divider()
    st.subheader("5. Ask Questions About This Document")
    doc_question = st.text_input("Enter your question:", value="What is this document about?", key="doc_qa_q")
    if st.button("💡 Answer from Document", key="btn_doc_qa"):
        if not doc_question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                with st.spinner("Analyzing document for the best answer..."):
                    qa_res = QuestionAnsweringSystem().answer(doc_question, doc_text)
                a1, a2 = st.columns([2.2, 1])
                a1.success(f"**Answer:** {qa_res['answer']}")
                a2.metric("Confidence", f"{qa_res['score'] * 100:.1f}%")
                st.caption(f"Engine: {qa_res.get('mode', 'Extractive QA')}")
                st.markdown(
                    render_qa_highlight(qa_res["context_snippet"], qa_res["start"], qa_res["end"]),
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                st.error(f"Document Q&A failed: {exc}")
