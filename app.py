"""NLP Intelligence System — Futuristic HUD Streamlit Dashboard."""

from __future__ import annotations

import streamlit as st

from modules.document_processing import render_document_intelligence_page
from modules.ner import render_ner_page
from modules.preprocessing import render_preprocessing_page
from modules.question_answering import render_qa_page
from modules.sentiment import render_sentiment_page
from modules.similarity import render_similarity_page
from modules.summarization import render_summarization_page
from modules.text_generation import render_text_generation_page
from utils.model_loader import get_device

st.set_page_config(
    page_title="NLP Intelligence System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Futuristic Sci-Fi HUD CSS
st.markdown(
    """
    <style>
    .stApp {
        background-color: #03131e;
        background-image:
            radial-gradient(circle at 80% 15%, rgba(0, 245, 212, 0.08), transparent 40%),
            radial-gradient(circle at 15% 85%, rgba(255, 107, 139, 0.07), transparent 40%),
            linear-gradient(rgba(0, 245, 212, 0.03) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0, 245, 212, 0.03) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 36px 36px, 36px 36px;
        color: #e0f7fa;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #051b29 0%, #03101a 100%);
        border-right: 1px solid rgba(0, 245, 212, 0.22);
    }
    .hud-banner {
        position: relative;
        background: linear-gradient(135deg, rgba(6, 36, 54, 0.85), rgba(3, 19, 30, 0.92));
        border: 1px solid rgba(0, 245, 212, 0.45);
        box-shadow: 0 0 22px rgba(0, 245, 212, 0.12), inset 0 0 18px rgba(0, 245, 212, 0.05);
        border-radius: 10px;
        padding: 18px 24px;
        margin-bottom: 18px;
    }
    .hud-title {
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        background: linear-gradient(90deg, #00f5d4, #38bdf8, #ff6b8b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hud-sub {
        color: #8be9fd;
        font-size: 0.9rem;
        margin-top: 4px;
        opacity: 0.88;
    }
    [data-testid="stMetric"] {
        background: rgba(6, 32, 48, 0.78);
        border: 1px solid rgba(0, 245, 212, 0.3);
        border-left: 3px solid #00f5d4;
        border-radius: 8px;
        padding: 12px 16px;
        box-shadow: 0 0 14px rgba(0, 245, 212, 0.08);
    }
    [data-testid="stMetricValue"] {
        color: #00f5d4 !important;
        font-weight: 700;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #00f5d4, #0ea5e9) !important;
        color: #03131e !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 6px !important;
        box-shadow: 0 0 16px rgba(0, 245, 212, 0.35);
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 0 24px rgba(0, 245, 212, 0.6);
        transform: translateY(-1px);
    }
    .stTextArea textarea, .stTextInput input {
        background-color: rgba(6, 28, 42, 0.9) !important;
        border: 1px solid rgba(0, 245, 212, 0.3) !important;
        color: #e0f7fa !important;
        border-radius: 8px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

device_name = get_device().upper()

with st.sidebar:
    st.markdown("### ⚡ NLP CORE // HUD v2.0")
    st.caption(f"SYSTEM DEVICE: `{device_name}` • STATUS: `ONLINE`")
    st.divider()

    selected_module = st.radio(
        "SELECT MODULE",
        [
            "🏠 Home & Architecture",
            "1️⃣ Text Preprocessing & Analysis",
            "2️⃣ Sentiment Analysis",
            "3️⃣ Named Entity Recognition",
            "4️⃣ Text Summarization",
            "5️⃣ Semantic Similarity",
            "6️⃣ Question Answering",
            "7️⃣ Text Generation",
            "8️⃣ Document Intelligence",
        ],
    )

st.markdown(
    f"""
    <div class="hud-banner">
        <div class="hud-title">NLP Intelligence System</div>
        <div class="hud-sub">MODULAR DEEP LEARNING &amp; TRANSFORMER WORKBENCH • COMPUTE: {device_name}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if selected_module == "🏠 Home & Architecture":
    c1, c2, c3 = st.columns(3)
    c1.metric("Active Modules", "8 / 8")
    c2.metric("Deep Learning Engine", "PyTorch + HF")
    c3.metric("Compute Mode", device_name)

    st.markdown(
        """
        ### System Modules
        - ✅ **Module 1: Text Preprocessing & Analysis** — Cleaning, Tokenization, Stemming, Lemmatization, POS Tagging, N-grams & WordCloud.
        - ✅ **Module 2: Sentiment Analysis** — Fine-tuned DistilBERT (`sst-2`), Confidence Charts & Batch CSV Analysis.
        - ✅ **Module 3: Named Entity Recognition** — BERT-NER (`dslim/bert-base-NER`) + Date/Money extraction & inline entity highlighting.
        - ✅ **Module 4: Text Summarization** — DistilBART (`distilbart-cnn-12-6`) abstractive summarization & compression stats.
        - ✅ **Module 5: Semantic Similarity** — Sentence-BERT (`all-MiniLM-L6-v2`) 384-d embeddings, Cosine Vector Angle Diagram & Matrix Heatmap.
        - ✅ **Module 6: Question Answering** — DistilBERT SQuAD extractive QA over paragraphs and uploaded TXT/PDF docs.
        - ✅ **Module 7: Text Generation** — DistilGPT-2 autoregressive causal generation with temperature & top-p controls.
        - ✅ **Module 8: Document Intelligence** — Unified TXT/PDF pipeline combining Preprocessing, Sentiment, NER, Summary & Q&A.

        👈 Choose any module from the **SELECT MODULE** sidebar to begin!
        """
    )
elif selected_module == "1️⃣ Text Preprocessing & Analysis":
    render_preprocessing_page()
elif selected_module == "2️⃣ Sentiment Analysis":
    render_sentiment_page()
elif selected_module == "3️⃣ Named Entity Recognition":
    render_ner_page()
elif selected_module == "4️⃣ Text Summarization":
    render_summarization_page()
elif selected_module == "5️⃣ Semantic Similarity":
    render_similarity_page()
elif selected_module == "6️⃣ Question Answering":
    render_qa_page()
elif selected_module == "7️⃣ Text Generation":
    render_text_generation_page()
elif selected_module == "8️⃣ Document Intelligence":
    render_document_intelligence_page()
