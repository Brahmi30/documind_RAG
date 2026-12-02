# DocuMind — Full-Stack Multi-Format RAG Application

DocuMind is a general-purpose Retrieval-Augmented Generation (RAG) system built with **FastAPI**, **Streamlit**, **ChromaDB**, **SentenceTransformers**, **BM25**, and **Groq**. It supports uploading and querying `.pdf`, `.docx`, `.txt`, `.md`, and `.csv` documents with hybrid retrieval, document-level filtering, answerability gating, and inline source citations.

## Architecture

1. **Ingestion & Chunking (`src/ingest.py`, `src/chunking.py`)**
   - Extracts text from `.pdf` (`pypdf`), `.docx` (`python-docx`), `.md`, `.txt`, and `.csv` with normalized `source`, `page`, and `location` metadata.
   - Uses recursive separator-aware chunking (`CHUNK_SIZE = 1000`, `CHUNK_OVERLAP = 200`) and replaces stale chunks cleanly on re-upload.
2. **Hybrid Retrieval (`src/retrieve.py`, `src/embeddings.py`, `src/keyword.py`)**
   - Combines dense cosine similarity search (`sentence-transformers/all-MiniLM-L6-v2` in persistent ChromaDB) with custom BM25 keyword search (`K1 = 1.5`, `B = 0.75`).
   - Supports round-robin interleaving (default) or Reciprocal Rank Fusion (`DOCUMIND_FUSION=rrf`), optional short-query rewriting (`src/rewrite.py`), and `source_filter` scoping.
3. **Grounded Generation & Refusal (`src/ask.py`, `src/llm.py`)**
   - Applies a cosine-distance floor (`MAX_DISTANCE = 0.78`) and relative score drop-off (`MAX_DISTANCE_DELTA = 0.25`) before calling Groq (`openai/gpt-oss-20b`, `temperature = 0.1`).
   - Returns structured answers with inline citations (`[1]`, `[2]`), snippets, and explicit abstention (`"I don't know based on the provided documents."`) when evidence is insufficient.
4. **REST API & Web UI (`api.py`, `app.py`)**
   - **FastAPI (`api.py`)**: Exposes `/health`, `/upload`, `/documents`, `/documents/{doc_name}`, `/ask`, and Swagger docs at `/docs`.
   - **Streamlit (`app.py`)**: Drag-and-drop multi-file uploader, active document management, document scope filter, chat interface, grounded/refused badges, and expandable citation cards.

## Quickstart

### 1. Setup Environment
```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS/Linux:
# source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env and set your GROQ_API_KEY
```

### 2. Run the Full-Stack App
Open two terminals in the project root:

**Terminal 1 — FastAPI Backend:**
```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```
Interactive API docs: `http://localhost:8000/docs`

**Terminal 2 — Streamlit Frontend:**
```bash
streamlit run app.py
```
Web UI: `http://localhost:8501`

## CLI & Evaluation Usage

```bash
# Batch-ingest documents in ./data
python -m src.ingest

# Ask a question via CLI
python -m src.ask "What are the Avalanche chain types?"

# Run retrieval & end-to-end evaluations
python -m eval.run_eval --hybrid
python -m eval.run_answers --which all

# Run automated tests
pytest -v
```

## Project Structure

```text
documind/
├── api.py                 # FastAPI REST backend
├── app.py                 # Streamlit web frontend
├── check_key.py           # Groq API key & .env precedence diagnostic
├── requirements.txt       # Top-level project dependencies
├── .env.example           # Environment variable template
├── PROJECT_HISTORY.md     # Detailed architecture, hyperparameters, and eval history
├── src/                   # Core RAG pipeline modules
│   ├── config.py
│   ├── ingest.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── keyword.py
│   ├── retrieve.py
│   ├── rewrite.py
│   ├── llm.py
│   └── ask.py
├── eval/                  # Evaluation scripts, labelled datasets, and JSON reports
├── tests/                 # Unit and FastAPI integration tests
└── data/                  # Sample PDF documents
```
