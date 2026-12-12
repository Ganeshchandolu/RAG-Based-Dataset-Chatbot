# RAG-Based Dataset Chatbot

A production-structured **Retrieval-Augmented Generation (RAG)** chatbot built with **Python**, **Pandas**, **Sentence-Transformers**, **FAISS**, **Streamlit**, and open-weight LLMs (**Groq**, **Ollama**, and **Hugging Face**).

The chatbot answers user questions **strictly** from a supplied CSV or JSON dataset. When the dataset does not contain supporting evidence, it refuses to guess and responds with:

> `"I could not find this information in the provided dataset."`

---

## Architecture

```mermaid
flowchart LR
    A["CSV / JSON Dataset"] --> B["Data Loader & Cleaner (Pandas)"]
    B --> C["Document Chunk Builder (with Metadata & IDs)"]
    C --> D["Sentence-Transformers Embeddings"]
    D --> E["FAISS Vector Index (Cosine Similarity)"]
    Q["User Question"] --> D
    D --> E
    E --> F["Top-k Relevant Records + Scores"]
    F --> G{"Similarity >= Threshold?"}
    G -- No --> R["Strict Refusal Message"]
    G -- Yes --> H["Grounded LLM Prompt (Context + Question Only)"]
    H --> I["Groq / Ollama / Hugging Face / Offline Mode"]
    I --> J["Grounded Answer + Citations"]
    R --> K["Streamlit Chat UI"]
    J --> K
```

---

## Features

### Core RAG Capabilities
- **Dataset Loading & Cleaning (`src/data_loader.py`)**: Reads CSV, JSON, and JSONL files; normalizes whitespace; removes empty rows, rows missing required fields, and duplicate records; and reports audit metrics (`raw_rows`, `clean_rows`, `duplicates_removed`, `missing_removed`).
- **Document Preparation (`src/document_builder.py`)**: Converts each cleaned row into a structured searchable text chunk while preserving record IDs (`FAQ-001`, `CS-101`, etc.) and column metadata.
- **Embeddings & Vector Search (`src/vector_store.py`)**: Encodes chunks with `SentenceTransformer` (`all-MiniLM-L6-v2` default), L2-normalizes vectors, and indexes them in `faiss.IndexFlatIP` for exact cosine similarity search (with disk save/load support).
- **Strict Grounding & Anti-Hallucination (`src/rag_pipeline.py`)**:
  - Enforces a similarity threshold guardrail before generation.
  - Sends **only** the retrieved top-k dataset context and the user question to the LLM with the system rule: *"Answer using only the retrieved context. If the context does not contain the answer, say: 'I could not find this information in the provided dataset.' Do not invent facts."*
- **Multi-Provider Open-Weight LLM Support (`src/llm_client.py`)**:
  - **Groq**: `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`
  - **Ollama**: Local open-weight models (`llama3.2`, `llama3.1`, `mistral`, `qwen2.5`, `gemma2`)
  - **Hugging Face Inference API**: `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3`
  - **Offline Extractive Mode**: Deterministic no-API-key fallback for offline verification

### Bonus Features Implemented
- **Retrieved Source Rows & Similarity Scores**: Expandable evidence cards under every answer with per-record similarity bars and JSON metadata.
- **Source Citations**: Record IDs (e.g., `[FAQ-009]`) extracted and displayed alongside answers.
- **Upload-Your-Own-Dataset Support**: Upload custom `.csv`, `.json`, or `.jsonl` files directly in the Streamlit sidebar.
- **Conversation History**: Full multi-turn chat log with quick-test sample prompts.
- **Evaluation Lab Tab & CLI Report Generator**: 12-question benchmark (`4 factual`, `4 paraphrased`, `4 out-of-dataset`) computing `Hit@K`, `MRR`, `Grounded Accuracy`, and `Out-of-Dataset Refusal Accuracy`, with downloadable Markdown reports.

---

## Project Structure

```text
Rag-Based-Dataset-Chatbot/
├── app.py                         # Streamlit UI (Chatbot, Dataset Explorer, Evaluation Lab)
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment variable template
├── data/
│   ├── university_faq.csv         # Primary dataset: Northbridge University FAQ (46 raw -> 44 clean rows)
│   └── courses_catalog.json       # Secondary JSON dataset: University Courses Catalog (8 courses)
├── src/
│   ├── config.py                  # Settings, model catalogs, and strict RAG prompt templates
│   ├── data_loader.py             # CSV/JSON ingestion and missing/duplicate cleaning
│   ├── document_builder.py        # Row-to-document text conversion and metadata extraction
│   ├── vector_store.py            # Sentence-Transformers + FAISS cosine index
│   ├── llm_client.py              # Groq, Ollama, Hugging Face, and Offline Extractive clients
│   ├── rag_pipeline.py            # End-to-end RAG orchestrator with strict grounding
│   └── evaluator.py               # 12-question retrieval and groundedness evaluation suite
├── scripts/
│   └── run_evaluation.py          # CLI script to generate reports/test_report.md
├── tests/
│   ├── test_data_loader.py        # Dataset loading & cleaning tests
│   ├── test_document_builder.py   # Chunking & metadata tests
│   ├── test_vector_store.py       # FAISS indexing & search tests
│   └── test_rag_pipeline.py       # Grounding prompt, citations & refusal tests
├── reports/
│   └── test_report.md             # Recorded 12-question evaluation report
└── screenshots/                   # Screenshots of the working Streamlit interface
```

---

## Setup & Installation

### 1. Create and Activate a Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(On macOS/Linux: `source .venv/bin/activate`)*

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configure an LLM Provider (Optional for Offline Mode, Required for Live LLMs)
Copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
```
Then configure **one** of the following:
- **Groq (Recommended Cloud API)**: Sign up at GroqCloud, create an API key, and set `GROQ_API_KEY=gsk_...` in `.env` (or paste it into the Streamlit sidebar).
- **Ollama (Local Open-Weight LLM)**: Install Ollama, pull a model (e.g., `ollama pull llama3.2`), and run `ollama serve`.
- **Hugging Face**: Set `HF_TOKEN=hf_...` in `.env` (or enter it in the sidebar).

---

## Running the Chatbot

```powershell
streamlit run app.py
```
Then open the displayed local URL (typically `http://localhost:8501`) in your browser.

---

## Running Tests & Generating the Evaluation Report

### Unit Tests
```powershell
pytest -v
```

### Generate the 12-Question Test Report
Using Offline Extractive Mode (no API key needed):
```powershell
python scripts/run_evaluation.py --provider offline_extractive
```

Using Groq (with `GROQ_API_KEY` set in `.env`):
```powershell
python scripts/run_evaluation.py --provider groq --model llama-3.3-70b-versatile
```

Using Ollama (with `ollama serve` running):
```powershell
python scripts/run_evaluation.py --provider ollama --model llama3.2
```

---

## Minimum Deliverables Mapping

1. **Source dataset**: `data/university_faq.csv` (plus `data/courses_catalog.json`)
2. **Python source code**: `app.py` and `src/`
3. **Dependencies**: `requirements.txt`
4. **Setup/run instructions**: `README.md`
5. **Screenshots**: `screenshots/`
6. **Test report (>= 10 questions)**: `reports/test_report.md`
