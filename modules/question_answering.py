"""Module 6: Extractive + Semantic-Retrieval Question Answering (PyTorch + DistilBERT SQuAD + Sentence-BERT)."""

from __future__ import annotations

import re
from typing import Any

import streamlit as st
import torch
from pypdf import PdfReader
from sklearn.metrics.pairwise import cosine_similarity

from modules.summarization import TextSummarizer
from utils.model_loader import load_embedding_model, load_qa_model
from utils.visualization import render_qa_highlight


def read_uploaded_document(uploaded_file: Any) -> str:
    """Extract text from an uploaded .txt or .pdf file."""
    if uploaded_file is None:
        return ""
    filename = uploaded_file.name.lower()
    if filename.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        raw = "\n".join(page.extract_text() or "" for page in reader.pages)
        raw = re.sub(r"-\s*\n\s*", "", raw)
        return re.sub(r"\s+", " ", raw).strip()
    return uploaded_file.read().decode("utf-8", errors="ignore").strip()


OVERVIEW_PATTERNS = (
    "is this document about",
    "is the document about",
    "is this paper about",
    "this document about",
    "this paper about",
    "what is this about",
    "summarize",
    "summary",
    "main topic",
    "overview",
)


class QuestionAnsweringSystem:
    """Question Answering with Semantic Chunk Retrieval (RAG) + DistilBERT SQuAD."""

    def __init__(self) -> None:
        self.tokenizer, self.model, self.device = load_qa_model()

    @staticmethod
    def _is_overview_question(question: str) -> bool:
        q_low = question.lower().strip(" ?.!").strip()
        return any(pat in q_low for pat in OVERVIEW_PATTERNS)

    def _answer_chunk(self, question: str, chunk: str) -> dict[str, Any]:
        inputs = self.tokenizer(
            question,
            chunk,
            return_tensors="pt",
            truncation="only_second",
            max_length=512,
            return_offsets_mapping=True,
        )
        offset_mapping = inputs.pop("offset_mapping")[0].tolist()
        sequence_ids = inputs.sequence_ids(0)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        start_probs = torch.softmax(outputs.start_logits[0].cpu(), dim=-1)
        end_probs = torch.softmax(outputs.end_logits[0].cpu(), dim=-1)

        context_indices = [i for i, sid in enumerate(sequence_ids) if sid == 1]
        if not context_indices:
            return {"answer": "", "score": 0.0, "start": 0, "end": 0, "context_snippet": chunk}

        best_score = -1.0
        best_start_tok = context_indices[0]
        best_end_tok = context_indices[0]

        for s_idx in context_indices:
            for e_idx in range(s_idx, min(s_idx + 40, context_indices[-1] + 1)):
                if sequence_ids[e_idx] != 1:
                    break
                score = float((start_probs[s_idx] * end_probs[e_idx]).item())
                if score > best_score:
                    best_score = score
                    best_start_tok = s_idx
                    best_end_tok = e_idx

        char_start = offset_mapping[best_start_tok][0]
        char_end = offset_mapping[best_end_tok][1]
        return {
            "answer": chunk[char_start:char_end].strip(),
            "score": round(best_score, 4),
            "start": char_start,
            "end": char_end,
            "context_snippet": chunk,
        }

    def answer(self, question: str, context: str) -> dict[str, Any]:
        """Answer specific questions via Semantic Retrieval + SQuAD, or overview questions via DistilBART."""
        q = question.strip()
        ctx = re.sub(r"\s+", " ", context).strip()
        if not q or not ctx:
            raise ValueError("Both context and question must be provided.")

        # Handle broad "what is this document about?" questions cleanly with DistilBART
        if self._is_overview_question(q) and len(ctx.split()) >= 20:
            summarizer = TextSummarizer()
            sum_res = summarizer.summarize(ctx[:3500], min_length=30, max_length=110)
            return {
                "answer": sum_res["summary"],
                "score": 1.0,
                "start": 0,
                "end": min(len(ctx), 300),
                "context_snippet": ctx[:2200],
                "mode": "Document Overview (DistilBART)",
            }

        chunk_size = 1600
        overlap = 250
        chunks: list[str] = []
        if len(ctx) <= chunk_size:
            chunks = [ctx]
        else:
            start = 0
            while start < len(ctx):
                chunks.append(ctx[start : start + chunk_size])
                start += chunk_size - overlap

        # Semantic Retrieval: rank chunks by Sentence-BERT similarity to the question
        if len(chunks) > 3:
            embedder = load_embedding_model()
            q_vec = embedder.encode([q], normalize_embeddings=True)
            c_vecs = embedder.encode(chunks[:30], normalize_embeddings=True)
            sims = cosine_similarity(q_vec, c_vecs)[0]
            top_indices = sims.argsort()[-3:][::-1]
            candidate_chunks = [chunks[i] for i in top_indices]
        else:
            candidate_chunks = chunks

        best: dict[str, Any] | None = None
        for chunk in candidate_chunks:
            res = self._answer_chunk(q, chunk)
            if best is None or res["score"] > best["score"]:
                best = res

        assert best is not None
        if best["score"] < 0.20 and len(best["context_snippet"].split()) >= 20:
            summarizer = TextSummarizer()
            sum_res = summarizer.summarize(best["context_snippet"], min_length=20, max_length=85)
            return {
                "answer": sum_res["summary"],
                "score": best["score"],
                "start": best["start"],
                "end": best["end"],
                "context_snippet": best["context_snippet"],
                "mode": "Semantic Retrieval + DistilBART (Low-Confidence Extractive Fallback)",
            }

        best["mode"] = "Extractive QA (Sentence-BERT + DistilBERT SQuAD)"
        return best


SAMPLE_QA_CONTEXT = (
    "The Transformer architecture was introduced in 2017 in the landmark paper 'Attention Is All You Need' "
    "by researchers at Google. Unlike recurrent neural networks (RNNs) that process words sequentially, "
    "Transformers use self-attention mechanisms to process all tokens in parallel. "
    "BERT (Bidirectional Encoder Representations from Transformers), released in 2018, excels at "
    "understanding tasks such as sentiment analysis, named entity recognition, and question answering. "
    "Meanwhile, GPT models use a decoder-only architecture optimized for autoregressive text generation."
)


def render_qa_page() -> None:
    """Render Module 6 Streamlit dashboard."""
    st.header("6️⃣ Module 6: Question Answering System")
    st.caption(
        "Models: `all-MiniLM-L6-v2` (Retrieval) + `distilbert-base-cased-distilled-squad` (QA) + `DistilBART` (Overview) • "
        "Ask specific questions or ask 'What is this document about?'"
    )

    uploaded = st.file_uploader("Optional: Upload a .txt or .pdf document", type=["txt", "pdf"], key="qa_file")
    default_ctx = read_uploaded_document(uploaded) if uploaded else SAMPLE_QA_CONTEXT

    context = st.text_area("Context Passage / Document Text:", value=default_ctx, height=180)
    question = st.text_input("Ask a Question:", value="When was the Transformer architecture introduced?")

    if st.button("💡 Find Answer", type="primary"):
        if not context.strip() or not question.strip():
            st.warning("Please provide both a context passage and a question.")
            return

        try:
            with st.spinner("Searching document for the best answer..."):
                qa_sys = QuestionAnsweringSystem()
                res = qa_sys.answer(question, context)

            c1, c2 = st.columns([2.2, 1])
            c1.success(f"**Answer:** {res['answer']}")
            c2.metric("Confidence Score", f"{res['score'] * 100:.2f}%")
            st.caption(f"Engine: {res.get('mode', 'Extractive QA')}")

            st.subheader("🔎 Supporting Context (Answer Highlighted)")
            st.markdown(
                render_qa_highlight(res["context_snippet"], res["start"], res["end"]),
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.error(f"Question Answering failed: {exc}")
