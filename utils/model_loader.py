"""Centralized device detection, NLTK resource checks, and model caching utilities."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import nltk
import streamlit as st
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForQuestionAnswering,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    pipeline,
)


def get_device() -> str:
    """Return 'cuda' if a GPU is available, otherwise 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource(show_spinner="Checking NLTK language resources...")
def ensure_nltk_resources() -> dict[str, bool]:
    """Check and optionally download NLTK corpora; return availability flags."""
    resources = {
        "punkt_tab": "tokenizers/punkt_tab",
        "stopwords": "corpora/stopwords",
        "wordnet": "corpora/wordnet",
        "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
    }
    status: dict[str, bool] = {}
    for name, path in resources.items():
        try:
            nltk.data.find(path)
            status[name] = True
        except LookupError:
            try:
                status[name] = bool(nltk.download(name, quiet=True))
            except Exception:
                status[name] = False
    return status


SENTIMENT_MODEL_NAME = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"


@st.cache_resource(show_spinner="Loading DistilBERT Sentiment model (first run downloads ~268 MB)...")
def load_sentiment_model():
    """Load and cache the pretrained DistilBERT tokenizer and sequence classifier."""
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL_NAME)
    model.to(device)
    model.eval()
    return tokenizer, model, device


NER_MODEL_NAME = "dslim/bert-base-NER"


@st.cache_resource(show_spinner="Loading BERT-NER model (first run downloads ~433 MB)...")
def load_ner_pipeline():
    """Load and cache the pretrained BERT-NER token classification pipeline."""
    device_id = 0 if get_device() == "cuda" else -1
    tokenizer = AutoTokenizer.from_pretrained(NER_MODEL_NAME)
    model = AutoModelForTokenClassification.from_pretrained(NER_MODEL_NAME)
    return pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=device_id,
    )


SUMMARIZER_MODEL_NAME = "sshleifer/distilbart-cnn-12-6"


@st.cache_resource(show_spinner="Loading DistilBART Summarization model (first run downloads ~1.2 GB)...")
def load_summarizer_model():
    """Load and cache the pretrained DistilBART Seq2Seq tokenizer and model."""
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(SUMMARIZER_MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(SUMMARIZER_MODEL_NAME)
    model.to(device)
    model.eval()
    return tokenizer, model, device


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@st.cache_resource(show_spinner="Loading Sentence-BERT Embedding model (first run downloads ~90 MB)...")
def load_embedding_model():
    """Load and cache the SentenceTransformer model on CPU or GPU."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_NAME, device=get_device())


QA_MODEL_NAME = "distilbert/distilbert-base-cased-distilled-squad"


@st.cache_resource(show_spinner="Loading DistilBERT Question-Answering model (first run downloads ~261 MB)...")
def load_qa_model():
    """Load and cache the pretrained DistilBERT SQuAD tokenizer and QA model."""
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(QA_MODEL_NAME)
    model = AutoModelForQuestionAnswering.from_pretrained(QA_MODEL_NAME)
    model.to(device)
    model.eval()
    return tokenizer, model, device


GPT_MODEL_NAME = "distilgpt2"


@st.cache_resource(show_spinner="Loading DistilGPT-2 Causal LM (first run downloads ~353 MB)...")
def load_gpt_model():
    """Load and cache the pretrained DistilGPT-2 tokenizer and causal LM."""
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(GPT_MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(GPT_MODEL_NAME)
    model.to(device)
    model.eval()
    return tokenizer, model, device
