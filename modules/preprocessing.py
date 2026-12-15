"""Module 1: Text Preprocessing and Analysis (NLTK, Regex, WordCloud, Seaborn)."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any

import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.util import ngrams

from utils.model_loader import ensure_nltk_resources
from utils.visualization import generate_wordcloud_figure, plot_frequency_chart


class TextPreprocessor:
    """Reusable pipeline for cleaning, tokenizing, stemming, lemmatizing, and POS tagging."""

    FALLBACK_STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
        "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
        "will", "with", "this", "they", "their", "them", "like", "you", "your",
    }

    def __init__(self) -> None:
        self.nltk_status = ensure_nltk_resources()
        if self.nltk_status.get("stopwords"):
            self.stop_words = set(stopwords.words("english"))
        else:
            self.stop_words = self.FALLBACK_STOPWORDS
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer() if self.nltk_status.get("wordnet") else None

    @staticmethod
    def _fallback_lemmatize(word: str) -> str:
        if len(word) <= 3:
            return word
        if word.endswith("ies") and len(word) > 4:
            return word[:-3] + "y"
        if word.endswith("ing") and len(word) > 5:
            return word[:-3]
        if word.endswith("ed") and len(word) > 4:
            return word[:-2]
        if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
            return word[:-1]
        return word

    def process(
        self,
        text: str,
        lowercase: bool = True,
        remove_urls: bool = True,
        remove_punctuation: bool = True,
        remove_numbers: bool = False,
        remove_stopwords: bool = True,
        apply_stemming: bool = False,
        apply_lemmatization: bool = True,
    ) -> dict[str, Any]:
        """Run the full preprocessing pipeline and return intermediate + final artifacts."""
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        if self.nltk_status.get("punkt_tab"):
            sentences = sent_tokenize(text)
        else:
            sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]

        cleaned = text
        if remove_urls:
            cleaned = re.sub(r"https?://\S+|www\.\S+", "", cleaned)
        if lowercase:
            cleaned = cleaned.lower()
        if remove_numbers:
            cleaned = re.sub(r"\d+", "", cleaned)
        if remove_punctuation:
            cleaned = cleaned.translate(str.maketrans("", "", string.punctuation))
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        if self.nltk_status.get("punkt_tab"):
            raw_tokens = word_tokenize(cleaned) if cleaned else []
        else:
            raw_tokens = cleaned.split() if cleaned else []

        if raw_tokens and self.nltk_status.get("averaged_perceptron_tagger_eng"):
            pos_tags = nltk.pos_tag(raw_tokens)
        else:
            pos_tags = [(tok, "N/A (tagger not downloaded)") for tok in raw_tokens]

        if remove_stopwords:
            filtered_tokens = [tok for tok in raw_tokens if tok.lower() not in self.stop_words]
        else:
            filtered_tokens = list(raw_tokens)

        stemmed_tokens = [self.stemmer.stem(tok) for tok in filtered_tokens]
        if self.lemmatizer is not None:
            lemmatized_tokens = [self.lemmatizer.lemmatize(tok) for tok in filtered_tokens]
        else:
            lemmatized_tokens = [self._fallback_lemmatize(tok) for tok in filtered_tokens]

        if apply_stemming and not apply_lemmatization:
            final_tokens = stemmed_tokens
        elif apply_lemmatization:
            final_tokens = lemmatized_tokens
        else:
            final_tokens = filtered_tokens

        word_freq = Counter(final_tokens)
        bigrams = [" ".join(bg) for bg in ngrams(final_tokens, 2)] if len(final_tokens) >= 2 else []
        trigrams = [" ".join(tg) for tg in ngrams(final_tokens, 3)] if len(final_tokens) >= 3 else []

        lexical_diversity = round(len(set(final_tokens)) / len(final_tokens), 3) if final_tokens else 0.0
        avg_word_len = round(sum(len(w) for w in final_tokens) / len(final_tokens), 2) if final_tokens else 0.0

        return {
            "original_text": text,
            "cleaned_text": " ".join(final_tokens),
            "char_count": len(text),
            "raw_word_count": len(text.split()),
            "sentence_count": len(sentences),
            "final_token_count": len(final_tokens),
            "unique_token_count": len(set(final_tokens)),
            "lexical_diversity": lexical_diversity,
            "avg_word_length": avg_word_len,
            "raw_tokens": raw_tokens,
            "filtered_tokens": filtered_tokens,
            "stemmed_tokens": stemmed_tokens,
            "lemmatized_tokens": lemmatized_tokens,
            "final_tokens": final_tokens,
            "pos_tags": pos_tags,
            "top_unigrams": word_freq.most_common(10),
            "top_bigrams": Counter(bigrams).most_common(10),
            "top_trigrams": Counter(trigrams).most_common(10),
            "nltk_status": self.nltk_status,
        }


SAMPLE_TEXT = (
    "THE students are learning NLP and Deep Learning at CDAC Kharghar!!! "
    "They are studying tokenization, stemming, lemmatization, and Transformer models like BERT and GPT. "
    "Visit https://huggingface.co for open-source pretrained models. "
    "Natural Language Processing helps computers understand human language!"
)


def render_preprocessing_page() -> None:
    """Render Module 1 Streamlit dashboard."""
    st.header("1️⃣ Module 1: Text Preprocessing & Analysis")
    st.caption("Clean raw text, inspect tokenization, stemming vs. lemmatization, POS tags, n-grams, and word clouds.")

    user_text = st.text_area("Enter your text for preprocessing:", value=SAMPLE_TEXT, height=150)

    with st.expander("⚙️ Preprocessing Options", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        lowercase = c1.checkbox("Lowercase", value=True)
        remove_urls = c1.checkbox("Remove URLs", value=True)
        remove_punct = c2.checkbox("Remove Punctuation", value=True)
        remove_nums = c2.checkbox("Remove Numbers", value=False)
        remove_stops = c3.checkbox("Remove Stopwords", value=True)
        do_stem = c4.checkbox("Show Stemming (Porter)", value=True)
        do_lemma = c4.checkbox("Use Lemmatization (WordNet)", value=True)

    if st.button("🚀 Run Preprocessing & Analysis", type="primary"):
        if not user_text.strip():
            st.warning("Please enter valid text before running analysis.")
            return

        with st.spinner("Running NLTK preprocessing pipeline..."):
            processor = TextPreprocessor()
            result = processor.process(
                user_text,
                lowercase=lowercase,
                remove_urls=remove_urls,
                remove_punctuation=remove_punct,
                remove_numbers=remove_nums,
                remove_stopwords=remove_stops,
                apply_stemming=do_stem,
                apply_lemmatization=do_lemma,
            )

        missing = [k for k, ok in result["nltk_status"].items() if not ok]
        if missing:
            st.info(
                f"Using built-in fallbacks for NLTK resources not yet downloaded locally: `{', '.join(missing)}`."
            )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Characters", result["char_count"])
        m2.metric("Raw Words", result["raw_word_count"])
        m3.metric("Sentences", result["sentence_count"])
        m4.metric("Final Tokens", result["final_token_count"])
        m5.metric("Lexical Diversity", result["lexical_diversity"])

        st.subheader("🔄 Before vs. After Preprocessing")
        col_before, col_after = st.columns(2)
        with col_before:
            st.markdown("**Original Text**")
            st.info(result["original_text"])
        with col_after:
            st.markdown("**Cleaned & Processed Text**")
            st.success(result["cleaned_text"] or "(empty after filtering)")

        with st.expander("🔬 Inspect Tokenization, Stemming & Lemmatization"):
            st.write("**Raw Tokens:**", result["raw_tokens"])
            st.write("**After Stopword Removal:**", result["filtered_tokens"])
            if result["filtered_tokens"]:
                comp_df = pd.DataFrame({
                    "Filtered Token": result["filtered_tokens"],
                    "Porter Stem": result["stemmed_tokens"],
                    "WordNet Lemma": result["lemmatized_tokens"],
                })
                st.dataframe(comp_df, use_container_width=True)

        with st.expander("🏷️ Part-of-Speech (POS) Tagging", expanded=True):
            if result["pos_tags"]:
                pos_map = {
                    "CC": "Coordinating conjunction", "CD": "Cardinal number", "DT": "Determiner",
                    "EX": "Existential there", "IN": "Preposition / conjunction", "JJ": "Adjective",
                    "JJR": "Adjective, comparative", "JJS": "Adjective, superlative", "MD": "Modal",
                    "NN": "Noun, singular", "NNS": "Noun, plural", "NNP": "Proper noun, singular",
                    "NNPS": "Proper noun, plural", "PRP": "Personal pronoun", "PRP$": "Possessive pronoun",
                    "RB": "Adverb", "RBR": "Adverb, comparative", "RBS": "Adverb, superlative",
                    "TO": "to", "UH": "Interjection", "VB": "Verb, base form",
                    "VBD": "Verb, past tense", "VBG": "Verb, gerund/present participle",
                    "VBN": "Verb, past participle", "VBP": "Verb, non-3rd person singular",
                    "VBZ": "Verb, 3rd person singular", "WDT": "Wh-determiner", "WP": "Wh-pronoun",
                }
                pos_df = pd.DataFrame(
                    [(tok, tag, pos_map.get(tag, "Other")) for tok, tag in result["pos_tags"]],
                    columns=["Token", "POS Tag", "Meaning"],
                )
                st.dataframe(pos_df, use_container_width=True)
            else:
                st.info("No tokens available for POS tagging.")

        st.subheader("📊 Word Frequency, N-Grams & Word Cloud")
        row1_col1, row1_col2 = st.columns(2)
        with row1_col1:
            st.pyplot(plot_frequency_chart(result["top_unigrams"], "Top Unigrams", palette="crest"), use_container_width=True)
        with row1_col2:
            st.pyplot(plot_frequency_chart(result["top_bigrams"], "Top Bigrams", palette="magma"), use_container_width=True)

        row2_col1, row2_col2 = st.columns(2)
        with row2_col1:
            st.pyplot(plot_frequency_chart(result["top_trigrams"], "Top Trigrams", palette="viridis"), use_container_width=True)
        with row2_col2:
            st.markdown("##### ☁️ Word Cloud")
            st.pyplot(generate_wordcloud_figure(result["cleaned_text"]), use_container_width=True)
