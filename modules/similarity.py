"""Module 5: Semantic Similarity & Sentence Embeddings (Sentence-BERT + Cosine Similarity)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

from utils.model_loader import load_embedding_model
from utils.visualization import plot_cosine_vector_diagram, plot_similarity_heatmap


class SemanticSimilarityEngine:
    """Compute contextual sentence embeddings and cosine similarity using Sentence-BERT."""

    def __init__(self) -> None:
        self.model = load_embedding_model()

    @staticmethod
    def lexical_jaccard(text_a: str, text_b: str) -> float:
        """Compute simple word-overlap Jaccard similarity for comparison."""
        words_a = set(re.findall(r"\w+", text_a.lower()))
        words_b = set(re.findall(r"\w+", text_b.lower()))
        if not words_a or not words_b:
            return 0.0
        return round(len(words_a & words_b) / len(words_a | words_b), 4)

    def compare_pair(self, text_a: str, text_b: str) -> dict[str, Any]:
        """Encode two texts and compute both semantic cosine and lexical Jaccard similarity."""
        a, b = text_a.strip(), text_b.strip()
        if not a or not b:
            raise ValueError("Both Sentence/Paragraph A and B must be non-empty.")

        embeddings = self.model.encode([a, b], normalize_embeddings=True)
        sem_score = float(cosine_similarity([embeddings[0]], [embeddings[1]])[0][0])
        lex_score = self.lexical_jaccard(a, b)

        return {
            "semantic_similarity": round(sem_score, 4),
            "lexical_jaccard": lex_score,
            "embedding_dim": int(embeddings.shape[1]),
        }

    def compare_matrix(self, sentences: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Encode multiple sentences and return (embeddings, cosine_similarity_matrix)."""
        cleaned = [s.strip() for s in sentences if s.strip()]
        if len(cleaned) < 2:
            raise ValueError("Please enter at least 2 sentences.")
        embeddings = self.model.encode(cleaned, normalize_embeddings=True)
        sim_matrix = np.round(cosine_similarity(embeddings), 4)
        return embeddings, sim_matrix


def render_similarity_page() -> None:
    """Render Module 5 Streamlit dashboard."""
    st.header("5️⃣ Module 5: Semantic Similarity & Sentence Embeddings")
    st.caption(
        "Model: `sentence-transformers/all-MiniLM-L6-v2` (384-dim contextual embeddings) • "
        "Measures meaning-based similarity beyond exact word matching."
    )

    tab_pair, tab_matrix = st.tabs(["⚖️ Compare Two Texts", "🗺️ Multi-Sentence Similarity Matrix"])

    with tab_pair:
        col_a, col_b = st.columns(2)
        with col_a:
            text_a = st.text_area(
                "Sentence / Paragraph A",
                value="How do I reset my account password?",
                height=120,
            )
        with col_b:
            text_b = st.text_area(
                "Sentence / Paragraph B",
                value="I forgot my login credentials and need help recovering access.",
                height=120,
            )

        if st.button("🔎 Calculate Similarity", type="primary", key="btn_sim_pair"):
            if not text_a.strip() or not text_b.strip():
                st.warning("Please fill in both text boxes.")
            else:
                try:
                    with st.spinner("Generating 384-d Sentence-BERT embeddings..."):
                        engine = SemanticSimilarityEngine()
                        res = engine.compare_pair(text_a, text_b)

                    sem = res["semantic_similarity"]
                    lex = res["lexical_jaccard"]

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Semantic Similarity (Cosine)", f"{sem:.4f} ({sem * 100:.1f}%)")
                    m2.metric("Lexical Overlap (Jaccard)", f"{lex:.4f} ({lex * 100:.1f}%)")
                    m3.metric("Embedding Dimensions", f"{res['embedding_dim']}d")

                    st.pyplot(plot_cosine_vector_diagram(sem, lex), use_container_width=True)

                    if sem >= 0.70:
                        st.success("High semantic similarity — both texts express closely related meanings.")
                    elif sem >= 0.40:
                        st.info("Moderate semantic similarity — partially related topics.")
                    else:
                        st.warning("Low semantic similarity — different meanings/topics.")

                    with st.expander("📘 Lexical vs. Semantic Similarity Explained"):
                        st.markdown(
                            """
                            - **Lexical Similarity (Jaccard / TF-IDF):** Counts *exact shared words*.
                              Notice how `"reset password"` and `"forgot login credentials"` share almost **0** words,
                              so lexical overlap is very low!
                            - **Semantic Similarity (Sentence-BERT Cosine):** Converts each sentence into a dense
                              **384-dimensional meaning vector** so synonyms and paraphrases sit close together in vector space.
                            """
                        )
                except Exception as exc:
                    st.error(f"Similarity calculation failed: {exc}")

    with tab_matrix:
        default_multi = (
            "I love studying machine learning and artificial intelligence.\n"
            "Deep learning and neural networks are fascinating AI topics.\n"
            "The dog and puppy are playing in the park.\n"
            "A fast sports car drove down the highway."
        )
        raw_lines = st.text_area("Enter sentences (one per line):", value=default_multi, height=150)
        if st.button("🗺️ Build Similarity Matrix", type="primary", key="btn_sim_matrix"):
            sents = [line.strip() for line in raw_lines.splitlines() if line.strip()]
            if len(sents) < 2:
                st.warning("Please enter at least 2 sentences.")
            else:
                try:
                    with st.spinner("Computing pairwise cosine similarity matrix..."):
                        engine = SemanticSimilarityEngine()
                        _, sim_matrix = engine.compare_matrix(sents)

                    st.pyplot(plot_similarity_heatmap(sents, sim_matrix), use_container_width=True)
                    df_sim = pd.DataFrame(
                        sim_matrix,
                        index=[f"S{i+1}" for i in range(len(sents))],
                        columns=[f"S{i+1}" for i in range(len(sents))],
                    )
                    st.dataframe(df_sim, use_container_width=True)
                except Exception as exc:
                    st.error(f"Matrix computation failed: {exc}")
