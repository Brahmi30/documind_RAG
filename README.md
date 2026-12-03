<img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/5e850256-4155-40a3-8523-431148dad3cd" /># DocuMind

**Ask questions about your own documents and get answers grounded in them, with citations.**

DocuMind is a Retrieval-Augmented Generation (RAG) app. Upload PDF, Word, text, Markdown or CSV files, ask a question in plain English, and it answers using only those files, shows which file and page each claim came from, and says *"I don't know"* when the answer isn't there.

- **Live demo (free tier):** [Streamlit app](https://learn-rage-with-me.streamlit.app/) · [API docs](https://documind-rag-pu4u.onrender.com/docs)
  Free hosting sleeps when idle, so the first request after a break can take a while.
- **Built with:** Python, FastAPI, Streamlit, ChromaDB, sentence-transformers, BM25, Groq

<img width="1366" height="768" alt="Screenshot (562)" src="https://github.com/user-attachments/assets/91fef358-29c4-4793-8c75-ce00eb610ef8" />


## Features

- **Multi-format ingestion:** `.pdf`, `.docx`, `.txt`, `.md`, `.csv`, with page or section locations kept for citations.
- **Hybrid retrieval:** meaning-based vector search plus BM25 keyword search, merged so rare exact terms are not lost.
- **Grounded answers with citations:** inline `[1]`, `[2]` markers mapped to file and page.
- **Abstention:** a distance filter plus a strict prompt make the system refuse instead of guessing.
- **Document scoping:** search one document, several, or all of them.
- **Optional query expansion:** short questions can be rewritten into full ones (off by default).
- **Evaluation tooling:** scripts to measure retrieval and full answers, and to verify test labels.

## How it works

```mermaid
flowchart LR
    U[User] --> S[Streamlit UI]
    S -->|HTTP| A[FastAPI backend]
    A --> I["Ingest: parse, chunk, embed"]
    I --> C[(ChromaDB)]
    A --> R["Retrieve: vector + BM25, interleave, filter"]
    C --> R
    R --> L["Groq LLM (gpt-oss-20b)"]
    L --> A
```

**When you upload a document**

1. Read the file (PDFs page by page; Word paragraphs and tables; text, Markdown and CSV in sections).
2. Split it into chunks (1000 characters, 200 overlap) using a splitter that prefers paragraph and sentence boundaries.
3. Embed each chunk with `all-MiniLM-L6-v2` (runs locally).
4. Store chunks, embeddings and labels (file, page, location) in ChromaDB. Re-uploading a file replaces its old chunks.

**When you ask a question**

1. *(Optional)* Expand a short question into a full one with the LLM.
2. Run vector search and BM25 keyword search.
3. Merge the two ranked lists by round-robin interleaving.
4. Drop weak matches using a distance floor and a relative drop-off.
5. If nothing is left, answer *"I don't know based on the provided documents."*
6. Otherwise send up to 6 numbered passages to the LLM with strict grounding rules.
7. Return the answer with citations.

## Tech stack

| Part | Tool | Why |
| --- | --- | --- |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Small, free, runs on CPU; loaded lazily once |
| Vector store | ChromaDB (persistent, cosine distance) | Local, no server to run |
| Keyword search | Custom BM25 (`src/keyword.py`) | No extra dependency; rewards rare terms |
| LLM | Groq, `openai/gpt-oss-20b` | Fast hosted inference; provider isolated in `src/llm.py` |
| File parsing | `pypdf`, `python-docx`, `csv` | Keeps page numbers and locations |
| Backend | FastAPI, Uvicorn | Typed REST API with auto docs at `/docs` |
| Frontend | Streamlit | Upload, document management, scoping and chat |
| Tests | pytest, httpx | Unit and API tests |

No LangChain or other RAG framework is used; the pipeline is plain Python.

## Project structure

```
documind/
├── api.py                  # FastAPI backend
├── frontend/app.py         # Streamlit web UI
├── src/
│   ├── config.py           # all settings (env-overridable)
│   ├── ingest.py           # parse, chunk, embed, store; list/delete documents
│   ├── chunking.py         # recursive, boundary-aware splitter
│   ├── embeddings.py       # lazy-loaded embedding model
│   ├── keyword.py          # BM25 index
│   ├── retrieve.py         # vector + keyword search, fusion
│   ├── rewrite.py          # optional short-query expansion
│   ├── llm.py              # grounded answer generation (Groq)
│   └── ask.py              # filtering, refusal logic, citations
├── eval/                   # evaluation scripts and question sets
├── tests/                  # pytest tests
├── data/                   # your documents for CLI ingestion (not committed)
└── requirements.txt
```

## Getting started

**Requirements:** Python 3.10 or newer and a free [Groq API key](https://console.groq.com).

```bash
git clone <your-repo-url>
cd documind
python -m venv venv
# Windows (PowerShell):  .\venv\Scripts\Activate.ps1
# macOS / Linux:         source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root (never commit it):

```
GROQ_API_KEY=your_key_here
```

**Run the backend**

```bash
python -m uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

Open http://localhost:8000/docs to try the API.

**Run the frontend** in a second terminal. Tell it where the backend is by creating `.streamlit/secrets.toml`:

```toml
DOCUMIND_API_URL = "http://localhost:8000"
```

```bash
streamlit run frontend/app.py
```

**Or use the command line**

```bash
python -m src.ingest                       # ingest everything in ./data
python -m src.ask "your question here"     # ask from the terminal
```

The first run downloads the embedding model (about 90 MB), so it needs internet and takes longer.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Status, model names, supported file types |
| POST | `/upload` | Upload and ingest one or more files |
| GET | `/documents` | List indexed documents and chunk counts |
| DELETE | `/documents/{doc_name}` | Remove a document from the index |
| POST | `/ask` | Ask a question (optionally scoped to documents) |

Request and response schemas are in the interactive docs at `/docs`.

Example `GET /health` response:

```json
{
  "status": "ok",
  "model": "openai/gpt-oss-20b",
  "embed_model": "sentence-transformers/all-MiniLM-L6-v2",
  "hybrid_default": true,
  "supported_extensions": [".pdf", ".docx", ".txt", ".md", ".csv"]
}
```

## Configuration

Defaults live in `src/config.py`. Settings with an environment variable can be overridden without editing code.

| Setting | Default | Environment variable | Meaning |
| --- | --- | --- | --- |
| Chunk size / overlap | 1000 / 200 | | Characters per chunk and shared edge text |
| Top-k | 6 | | Chunks sent to the LLM |
| Distance floor | 0.78 | `DOCUMIND_MAX_DISTANCE` | Drop matches farther than this |
| Relative drop-off | 0.25 | `DOCUMIND_MAX_DISTANCE_DELTA` | Also drop matches much worse than the best |
| Hybrid search | on | `DOCUMIND_HYBRID` | Vector plus keyword search |
| Query expansion | off | `DOCUMIND_REWRITE` | LLM rewrites short questions |
| Fusion method | interleave | `DOCUMIND_FUSION` | `interleave` or `rrf` |
| LLM model | `openai/gpt-oss-20b` | `GROQ_MODEL` | Groq model name |
| Index folder | `chroma_db` | `DOCUMIND_DB_PATH` | Where ChromaDB stores data |
| Data folder | `data` | `DOCUMIND_DATA_DIR` | Where the CLI looks for files |
| Collection | `documind` | `DOCUMIND_COLLECTION` | ChromaDB collection name |
| Debug output | off | `DOCUMIND_DEBUG` | Print distances and expanded queries |

`GROQ_API_KEY` is required. Keep it in `.env` locally, and in platform secrets when deployed.

## Evaluation

I tested DocuMind on three blockchain lecture decks (231 pages). The evaluation sets are small, so treat the numbers as evidence of behaviour, not as benchmarks.

| Experiment | Result | Settings |
| --- | --- | --- |
| Chunk size 400 vs 800 | 482 vs 252 chunks; both 23/25 Hit@4 (92%) | 400/80 vs 800/150, top-k 4 |
| Page-label review | 23/25 to 24/25 (three questions had several valid pages) | same |
| Hybrid vs vector-only, main set | 24/25 for both, no regressions | 800/150, top-k 4, floor 0.75 |
| Hybrid vs vector-only, 11 held-out questions | Hit@4 10/11 to 11/11; wrongly refused answers 1 to 0 | same |
| Query expansion, 11 held-out questions | 10/11 to 9/11, so not adopted | top-k 4, floor 0.64 |
| 10 unanswerable questions | refused 10/10 by the LLM (0/10 by distance alone) | floor 0.75 |
| 8 off-topic questions | 7/8 refused by distance, 8/8 overall | floor 0.75 |
| Automated tests | 10 passing | |

*Hit@k = the share of questions where a correct page appears in the top k results.*

**Read these numbers carefully**

- They were measured with the earlier settings above (chunk 800/150, top-k 4). The current defaults (1000/200, top-k 6, floor 0.78 plus drop-off) have not been re-benchmarked yet.
- The held-out questions guided the hybrid-search fix, so they behave as a development set. An untouched test set is still needed.
- Two questions were removed from the original 25-question main set: one whose answer exists only inside an image, and one that still fails (*"When not blockchain?"*, where the slide's wording differs from the question).
- One of the 10 unanswerable questions asks for a value that is only present in an image, so it is a limitation, not a success.
- A RAG system repeats its sources: one slide claimed Bitcoin halves rewards every 2016 blocks, and the system repeated it faithfully.

**Run the evaluations**

```bash
python -m eval.run_eval                    # retrieval: Hit@k and distances
python -m eval.run_eval --hybrid           # same, with hybrid search
python -m eval.run_answers                 # full answers, saved as JSON for manual review
python -m eval.verify_labels --file eval/questions_heldout.json   # check evidence quotes
python -m pytest -v                        # automated tests
```

## Design decisions

- **Hybrid search, merged by interleaving.** Embeddings blur rare terms: *"Reusable Proof of Work?"* ranked 12th behind eleven other Proof of Work slides, while keyword search ranked it first. Plain Reciprocal Rank Fusion buried that result because most top results overlapped between the two lists, so the default is round-robin interleaving.
- **Two layers against made-up answers.** A distance filter stops clearly unrelated questions, but it cannot tell "detail missing" from "detail present" (both score alike). A strict prompt does the rest, and the evaluation checks it.
- **Lazy model loading.** Importing the embedding model at start-up added about 80 seconds, so it loads on first use and is cached.
- **Query expansion is optional.** It showed no net gain in testing and once hurt a question, so it is off by default.

## Limitations

- No OCR: text inside images and scanned PDFs is not searchable.
- Answers that span several pages can be incomplete, and vague questions can retrieve the wrong passage.
- Citations are approximate: if the model omits `[n]` markers, all retrieved passages are listed.
- Files with the same name overwrite each other.
- BM25 is in-memory and tuned for English text.
- The API has open CORS and no authentication, and uploads are processed inside the request, so large uploads can block it. Do not expose it publicly with a real API key without adding authentication and rate limits.

## Known issues

- On the free-tier deployment, the first document upload can time out while the embedding model loads. 

## Roadmap

- Re-benchmark with the current defaults and build an untouched test set
- OCR for image-based documents
- Authentication, rate limiting and background ingestion
- Persistent storage for the index in deployment
- Docker packaging and CI tests on GitHub
- A step-by-step visual RAG learning interface

## Notes

- Do not commit `.env`, `venv/`, `chroma_db/`, or documents you do not have the right to share. The lecture slides used for evaluation are not included.

## Author

Konada Brahmi
