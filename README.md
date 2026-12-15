# 🧠 NLP Intelligence System

An end-to-end, modular **NLP Intelligence System** built with **Python, PyTorch, Hugging Face Transformers, Sentence-Transformers, NLTK, Scikit-learn, Matplotlib/Seaborn, and Streamlit** in a futuristic dark-HUD interface.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    U["User Input / TXT / PDF / CSV"] --> UI["Streamlit HUD (app.py)"]
    UI --> M1["1. Preprocessing & POS (NLTK)"]
    UI --> M2["2. Sentiment Analysis (DistilBERT SST-2)"]
    UI --> M3["3. NER + Date/Money (BERT-NER)"]
    UI --> M4["4. Summarization (DistilBART CNN)"]
    UI --> M5["5. Semantic Similarity (MiniLM-L6-v2)"]
    UI --> M6["6. Question Answering (DistilBERT SQuAD)"]
    UI --> M7["7. Text Generation (DistilGPT-2)"]
    UI --> M8["8. Document Intelligence (Unified Pipeline)"]
    M1 & M2 & M3 & M4 & M6 --> M8
    ML["utils/model_loader.py (@st.cache_resource)"] --> M1 & M2 & M3 & M4 & M5 & M6 & M7
    VIS["utils/visualization.py (Dark-HUD Charts)"] --> M1 & M2 & M3 & M5 & M6 & M8
```

---

## 📁 Project Folder Structure

```text
NLP_Intelligence_System/
├── .streamlit/
│   └── config.toml                 # Futuristic dark-HUD theme
├── app.py                          # Main Streamlit dashboard & sidebar router
├── requirements.txt                # Compatible Python dependencies
├── Launch_NLP_System.bat           # One-click Windows launcher
├── README.md                       # Project documentation
├── data/
│   ├── sample_reviews.csv          # Sample CSV for Module 2 batch sentiment
│   └── sample_document.txt         # Sample TXT for Module 8 Document Intelligence
├── modules/
│   ├── __init__.py
│   ├── preprocessing.py            # Module 1: Cleaning, Stemming, Lemmatization, POS, N-grams, WordCloud
│   ├── sentiment.py                # Module 2: DistilBERT Sentiment + CSV Batch Analysis
│   ├── ner.py                      # Module 3: BERT-NER + Date/Money Extraction
│   ├── summarization.py            # Module 4: DistilBART Abstractive Summarization
│   ├── similarity.py               # Module 5: Sentence-BERT Embeddings + Cosine Vector Diagram
│   ├── question_answering.py       # Module 6: DistilBERT SQuAD Extractive QA
│   ├── text_generation.py          # Module 7: DistilGPT-2 Causal Text Generation
│   └── document_processing.py      # Module 8: Unified TXT/PDF Document Intelligence
└── utils/
    ├── __init__.py
    ├── model_loader.py             # CPU/GPU detection & @st.cache_resource loaders
    └── visualization.py            # Dark-HUD Matplotlib/Seaborn charts & HTML highlighters
```

---

## 🤖 Models & Libraries Used

| Module | Model / Library | Size / Compute |
| :--- | :--- | :--- |
| **1. Preprocessing** | `nltk` (`punkt_tab`, `stopwords`, `wordnet`, `averaged_perceptron_tagger_eng`), `wordcloud` | CPU (instant) |
| **2. Sentiment Analysis** | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | ~268 MB (CPU/GPU) |
| **3. Named Entity Recognition** | `dslim/bert-base-NER` + Regex Date/Money | ~433 MB (CPU/GPU) |
| **4. Text Summarization** | `sshleifer/distilbart-cnn-12-6` | ~1.2 GB (CPU/GPU) |
| **5. Semantic Similarity** | `sentence-transformers/all-MiniLM-L6-v2` (384-d) | ~90 MB (CPU/GPU) |
| **6. Question Answering** | `distilbert/distilbert-base-cased-distilled-squad` | ~261 MB (CPU/GPU) |
| **7. Text Generation** | `distilgpt2` | ~353 MB (CPU/GPU) |
| **8. Document Intelligence** | `pypdf` + Modules 1, 2, 3, 4 & 6 | Reuses cached models |

> **Note:** Initial model downloads require internet access once; afterwards, models are cached locally in `~/.cache/huggingface/hub`.

---

## 🚀 Installation & Running

1. **Create & activate virtual environment** (if setting up fresh):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Run Streamlit:**
   ```powershell
   streamlit run app.py
   ```
   Or double-click **`Launch_NLP_System.bat`**.

---

## 🧪 Testing Examples

- **Module 1:** Paste text with URLs/punctuation and inspect POS tags, Porter stems vs. WordNet lemmas, n-grams, and WordCloud.
- **Module 2:** Upload `data/sample_reviews.csv`, select column `text`, and download `sentiment_results.csv`.
- **Module 3:** Test text containing names (`Sundar Pichai`), orgs (`Google DeepMind`), cities (`London`), dates (`December 14, 2026`), and money (`$50 million`).
- **Module 4:** Summarize multi-paragraph articles and compare Original vs. Summary word reduction %.
- **Module 5:** Compare `"How do I reset my account password?"` vs. `"I forgot my login credentials"` to see high semantic cosine similarity vs. low lexical overlap + the 2D Cosine Vector Angle Diagram.
- **Module 6:** Ask `"When was the Transformer architecture introduced?"` on the sample passage or an uploaded PDF.
- **Module 7:** Adjust `Temperature` (`0.3` vs `1.2`) and `Max New Tokens` on a prompt.
- **Module 8:** Upload `data/sample_document.txt` or any `.pdf`, click **Run Full Document Intelligence**, and ask questions at the bottom.

---

## 🔮 Future Improvements & Deployment

- **Vector Database RAG:** Add FAISS or ChromaDB for multi-PDF semantic chunk retrieval.
- **Multilingual Support:** Swap in `xlm-roberta` or multilingual Sentence-Transformers.
- **Deployment:** Deploy to **Streamlit Community Cloud**, **Hugging Face Spaces**, or containerize with **Docker** for cloud GPU inference.
