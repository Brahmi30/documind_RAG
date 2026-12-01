# DocuMind — Project History, Architecture, and Technical Reference

> **Verification Note:** This repository does not contain a `.git` history (`git` is uninitialized). Every setting, file path, model name, prompt, metric, and timeline event below is pulled directly from the current codebase, `.env` / `requirements.txt`, `eval/` datasets and JSON reports, and `DocuMind_Project_Context_Handoff.md`.

---

## 1. Project Overview & Current State

**DocuMind** is a Python Retrieval-Augmented Generation (RAG) application for multi-format document ingestion, hybrid retrieval (dense vector search + BM25 keyword search), distance-thresholded answerability gating, and grounded question answering with source/location citations.

Originally built as a local CLI pipeline for querying university blockchain lecture PDFs, it has been upgraded into a domain-agnostic full-stack application with a **FastAPI** REST backend and a **Streamlit** web interface.

### Current Capabilities
- **Multi-format document ingestion:** `.pdf`, `.docx`, `.txt`, `.md`, and `.csv` via `src/ingest.py` and `POST /upload`.
- **Hybrid retrieval:** Dense cosine similarity search (ChromaDB + `all-MiniLM-L6-v2`) combined with custom BM25 keyword search (`src/keyword.py`), fused via round-robin interleaving (default) or Reciprocal Rank Fusion (`DOCUMIND_FUSION=rrf`).
- **Optional short-query expansion:** Rewrites queries of $\le 6$ words into a self-contained question via Groq (`src/rewrite.py`) and fuses results from both the original and expanded query.
- **Document scoping:** Filter retrieval and Q&A by a single document or list of documents (`source_filter`) across both ChromaDB and BM25.
- **Grounded generation & abstention:** Uses a safe distance floor plus relative score drop-off filtering (`src/ask.py`) and a strict grounding prompt (`src/llm.py`) to return inline citations (`[1]`, `[2]`) or `"I don't know based on the provided documents."`.
- **Current local index snapshot (`chroma_db/`):** Verified via live `GET /documents` probe on the default `documind` collection: **3 documents, 252 chunks total** — `BCT unit1.pdf` (83 chunks), `BCT Unit2.pdf` (62 chunks), and `BCT Unit5.pdf` (107 chunks).

### Entry Points
| Entry Point | Purpose | Command |
| :--- | :--- | :--- |
| **FastAPI Backend** | REST API + interactive Swagger UI (`/docs`) | `.\venv\Scripts\python.exe -m uvicorn api:app --reload --host 0.0.0.0 --port 8000` |
| **Streamlit Frontend** | Web UI for upload, document management, scoping, and chat | `.\venv\Scripts\python.exe -m streamlit run app.py` |
| **CLI Ingestion** | Batch-ingest supported files from `./data` into ChromaDB | `.\venv\Scripts\python.exe -m src.ingest` |
| **CLI Q&A** | Ask a single question from the terminal (`DOCUMIND_DEBUG=1`, `DOCUMIND_REWRITE=1`, `DOCUMIND_HYBRID=1`) | `.\venv\Scripts\python.exe -m src.ask "your question"` |
| **Retrieval Eval** | Measure Hit@K and distance behavior against labelled JSON questions | `.\venv\Scripts\python.exe -m eval.run_eval` |
| **End-to-End Answer Eval** | Run `src.ask.answer()` across question sets and save JSON report | `.\venv\Scripts\python.exe -m eval.run_answers` |
| **Eval Utilities** | Verify evidence quotes (`eval/verify_labels.py`), inspect ranks (`eval/rank_check.py`), inspect chunks (`eval/peek.py`) | `.\venv\Scripts\python.exe -m eval.verify_labels` |
| **Env / Key Diagnostic** | Verify active `GROQ_API_KEY` precedence and test Groq call | `.\venv\Scripts\python.exe check_key.py` |
| **Threshold Probe** | Print top-1 distances across 5 question difficulty buckets | `.\venv\Scripts\python.exe tune.py` |
| **Automated Tests** | Unit + API integration tests (`tests/test_chunking.py`, `tests/test_pipeline_and_api.py`) | `.\venv\Scripts\python.exe -m pytest -v` |

---

## 2. Models & Tools Used

| Component | Exact Implementation / Package | Why Chosen (from Code Comments & Project Docs) |
| :--- | :--- | :--- |
| **Embedding Model** | `sentence-transformers/all-MiniLM-L6-v2` via `sentence-transformers` (`src/embeddings.py`, `src/config.py`) | Lightweight local Hugging Face model; loaded lazily once via `@lru_cache(maxsize=1)` with `normalize_embeddings=True` so cosine similarity behaves cleanly (`1 - dot(q, e)`). Lazy import inside `_model()` prevents ~80s cold import blocking during FastAPI startup. |
| **Vector Store / Index** | `chromadb.PersistentClient(path="chroma_db")` (`src/ingest.py`) | Local persistent vector database without external infrastructure; configured with `metadata={"hnsw:space": "cosine"}` so Chroma returns cosine distance (`1 - cosine_similarity`, lower = closer). |
| **Keyword Search Index** | Custom `BM25Index` (`src/keyword.py`, `K1 = 1.5`, `B = 0.75`) | No extra dependencies. Added because dense embeddings capture semantic meaning but blur rare exact terms (e.g., `"Reusable Proof of Work?"`), whereas BM25 rewards high-IDF rare words. |
| **Fusion Strategy** | Round-robin `interleave_hits` (default for hybrid) and `merge_hits` RRF (`rrf_k = 60`) (`src/retrieve.py`) | Code comment notes that in practice 7 of the top 10 pages overlapped between vector and keyword lists, causing a page found only by keywords to sink to rank 8 under plain RRF. Interleaving alternates unseen hits (`vector #1, keyword #1, ...`) so rare-term keyword matches are not buried. `fill_distances()` fills real cosine distance (`1 - dot(q, e)`) for keyword-only hits so distance thresholding still works. |
| **LLM Provider & Model** | `groq` SDK; `.env` and `src/config.py` default both set `GROQ_MODEL=openai/gpt-oss-20b` *(earlier Week-1 default was `llama-3.1-8b-instant`)* | Fast hosted inference via Groq API; centralized in `src/config.py` and isolated in `src/llm.py` and `src/rewrite.py` for clean provider swapping. |
| **PDF Extraction** | `pypdf` (`PdfReader`) (`src/ingest.py`) | Extracts page-by-page text from text-extractable PDFs while preserving 1-based page numbers for citations. |
| **Multi-Format Parsing** | `python-docx` (`.docx` paragraphs & tables), Python `csv` (`.csv` row batches), `re` / `pathlib` (`.md` ATX headings, `.txt` line blocks) (`src/ingest.py`) | Extends ingestion beyond PDFs while normalizing every chunk to `source`, 1-based `page`, and human-readable `location` (`Page N`, `Section: ...`, `Lines A-B`, `Rows A-B`). |
| **Chunking** | Custom recursive separator-aware splitter (`src/chunking.py`) | Replaces naive whitespace collapsing with hierarchical separators (`\n\n`, `\n`, `. `, `? `, `! `, `; `, `, `, ` `, `""`) so dense prose preserves paragraph/sentence boundaries while slides still split cleanly. |
| **REST Backend** | `fastapi`, `uvicorn`, `python-multipart`, `pydantic` (`api.py`) | Clean typed REST API with `CORSMiddleware`, file upload support, and auto-generated Swagger UI at `/docs`. |
| **Web Frontend** | `streamlit`, `requests` (`app.py`) | Rapid interactive UI with drag-and-drop multi-file uploads, document management sidebar, scope filtering, chat history, visual ground/refusal badges, and expandable citation cards. |
| **Config & Testing** | `python-dotenv`, `pytest`, `httpx` | `.env` management (`load_dotenv()`) and offline unit + `ASGITransport` FastAPI endpoint testing. |

*(Note: No LangChain or external RAG orchestration framework is used anywhere in the codebase.)*

---

## 3. Saved Hyperparameters & Thresholds

### Current Configuration (`src/config.py`, `.env`, and Module Constants)
| Parameter | Current Value | Earlier Week-1 Value (Handoff) | Location |
| :--- | :--- | :--- | :--- |
| `EMBED_MODEL` | `"sentence-transformers/all-MiniLM-L6-v2"` | `"sentence-transformers/all-MiniLM-L6-v2"` | `src/config.py` |
| `DB_PATH` | `"chroma_db"` (env `DOCUMIND_DB_PATH`) | `"chroma_db"` | `src/config.py` |
| `DATA_DIR` | `"data"` (env `DOCUMIND_DATA_DIR`) | `"data"` | `src/config.py` |
| `DEFAULT_COLLECTION` | `"documind"` (env `DOCUMIND_COLLECTION`) | `"documind"` | `src/config.py` |
| `SUPPORTED_EXTENSIONS` | `(".pdf", ".docx", ".txt", ".md", ".csv")` | `*.pdf` only | `src/config.py` |
| `CHUNK_SIZE` | `1000` chars | `800` chars | `src/config.py` |
| `CHUNK_OVERLAP` | `200` chars | `150` chars | `src/config.py` |
| `TOP_K` | `6` | `4` | `src/config.py` |
| `MAX_DISTANCE` | `0.78` (env `DOCUMIND_MAX_DISTANCE`) | `0.75` | `src/config.py` |
| `MAX_DISTANCE_DELTA` | `0.25` (env `DOCUMIND_MAX_DISTANCE_DELTA`) | Not implemented | `src/config.py` |
| `DEFAULT_HYBRID` | `True` (`DOCUMIND_HYBRID` default `"1"`) | `False` (`"0"` unless flag set) | `src/config.py`, `src/ask.py` |
| `DEFAULT_REWRITE` | `False` (`DOCUMIND_REWRITE` default `"0"`) | `False` | `src/config.py`, `src/ask.py` |
| `HYBRID_POOL` | `10` candidates per list before fusion | `10` | `src/retrieve.py` |
| `rrf_k` | `60` (when `DOCUMIND_FUSION=rrf`) | `60` | `src/retrieve.py` |
| `BM25 K1, B` | `K1 = 1.5`, `B = 0.75` | `K1 = 1.5`, `B = 0.75` | `src/keyword.py` |
| `GROQ_MODEL` | `"openai/gpt-oss-20b"` (`.env` & `config.py` fallback) | `"llama-3.1-8b-instant"` | `.env`, `src/config.py` |
| Answer Generation Params | `temperature = 0.1`, `max_tokens = 1024`, `timeout = 30.0` | `temperature = 0.1`, no `max_tokens`/timeout | `src/llm.py` |
| Query Rewrite Params | `MAX_WORDS = 6`, `MAX_OUTPUT_WORDS = 40`, `temperature = 0`, `max_tokens = 80`, `timeout = 15.0` | Same `6` / `40` / `0`, no `max_tokens`/timeout | `src/rewrite.py` |
| Batch Upsert / Section Grouping | Upsert batch `200`; `.txt` `40` lines/section; `.csv` `20` rows/section | Single upsert per PDF | `src/ingest.py` |

### Exact Configured Prompts & Refusal String

**Answer Generation System Prompt (`src/llm.py`):**
```text
You are DocuMind, a precise document question-answering assistant.
Answer the user's question using ONLY the numbered context passages provided below.

Rules:
1. Grounding: Every claim in your answer must be directly supported by the provided context passages. Do not use outside knowledge, assumptions, or extrapolated facts.
2. Refusal: If the provided passages do not contain enough information to answer the question, reply with this exact sentence and nothing else:
"I don't know based on the provided documents."
3. Citations: Cite supporting passages inline using their bracketed numbers like [1] or [2]. Multiple sources can be cited like [1][3].
4. Clarity: Be concise, accurate, and use clean markdown formatting (such as bullet points) when helpful.
```

**Query Rewrite System Prompt (`src/rewrite.py`):**
```text
Rewrite the user's short search query as ONE complete, self-contained question
for retrieving relevant passages from a document knowledge base.
Rules:
- Keep the original meaning and domain. Do NOT answer the question.
- Do NOT add facts, names, entities, or numbers that are not in the query.
- Expand an abbreviation only if it is unambiguous.
- Output only the rewritten question on a single line, nothing else.
```
*(Earlier pre-upgrade `src/rewrite.py` included `DOMAIN = "blockchain technology"` and instructed `"for searching lecture slides about {DOMAIN}"`.)*

**Exact Refusal Constant (`src/ask.py`):**
```python
NOT_FOUND = "I don't know based on the provided documents."
```
Refusal detection (`_is_refusal`) normalizes curly apostrophes (`’` $\to$ `'`) and checks `.strip().lower().startswith("i don't know")`.

---

## 4. Development Timeline, Challenges & Fixes

### Phase 1: Initial Local PDF Pipeline & Chunking Experiments
- **What was built:** `pypdf` page extraction $\to$ custom character chunking (`800` chars / `150` overlap; `README.md` also documents testing `400` / `80` in `documind_400` vs `documind_800`) $\to$ `all-MiniLM-L6-v2` embeddings $\to$ persistent ChromaDB (`hnsw:space: cosine`) $\to$ Groq generation (`llama-3.1-8b-instant`) with `[1]`/`[2]` citations (`src/ask.py`, `src/llm.py`).
- **Diagnostic tooling added:**
  - `check_key.py` was built after encountering environment-variable precedence issues where a terminal `GROQ_API_KEY` silently overrides `.env` because `load_dotenv()` preserves pre-existing shell variables.
  - `eval/peek.py` was created to inspect exact stored chunk text per `(source, page)`.

### Phase 2: Evaluation Dataset Construction & Label Verification
- **Challenge:** LLM-generated evaluation page labels can be inaccurate, and single-page labels missed valid multi-slide answers; additionally, some slide details (e.g., SHA-256 initial buffer values in an image) were missing from extracted text.
- **Diagnosis & Fix:**
  - Built `eval/verify_labels.py` to match `"evidence"` quotes from `eval/questions_heldout.json` (11 questions) against `documind_800` chunks (`OK`, `PARTIAL`, `NOT FOUND`, `NO TEXT`).
  - Expanded multi-page ground-truth expectations (e.g., `BCT Unit5.pdf` `[60, 2]`, `[85, 87, 88]`; `BCT unit1.pdf` `[13, 15, 16]`, `BCT Unit2.pdf` `[4, 8]`, `[5, 12]`) and refined `eval/questions.json` from an earlier 25-answerable set (seen in `eval/answers_answerable.json`, which included the abstained SHA-256 buffer question on p. 15 and `"When not blockchain?"` on p. 64) to 23 answerable + 10 unanswerable questions (`33` total).

### Phase 3: Retrieval Misses, Query Rewriting & Hybrid Search (BM25 + Interleaving)
- **Challenge 1 (Short/vague query miss):** In the 25-question retrieval log recorded in `DocuMind_Project_Context_Handoff.md`, both vector-only and hybrid achieved **24/25 (96.0%) Hit@4**, missing **"When not blockchain?"** (expected `BCT Unit5.pdf` p. 64; closest chunk distance `0.372`; median correct-chunk distance `~0.371`, max `0.559`; in `eval/answers_answerable.json` it cited p. 91 instead of p. 64).
- **Diagnosis & Fix 1:** Built `eval/rank_check.py` (showing `"When not blockchain?"` vs `"When should I use a database instead of blockchain?"`) and added `src/rewrite.py` (`MAX_WORDS = 6`, `temperature=0`, `STATS` tracking, silent fallback) to search both the original and LLM-expanded query when `DOCUMIND_REWRITE=1`.
- **Challenge 2 (Rare exact-term miss on held-out set):** On the 11-question held-out set (`eval/questions_heldout.json`), vector-only achieved **10/11 (90.9%) Hit@4** (`eval/heldout_baseline.json`): it missed and wrongly abstained on **"Reusable Proof of Work?"** (`BCT unit1.pdf` p. 9), because dense embeddings matched generic Proof-of-Work slides instead of the single slide containing `"reusable"`.
- **Diagnosis & Fix 2:** Added custom BM25 keyword search (`src/keyword.py`) and hybrid fusion (`src/retrieve.py`), raising held-out performance to **11/11 (100%) Hit@4** and **11/11 expected-page citations** (`eval/heldout_hybrid.json`).
- **Challenge 3 (Plain RRF burying keyword-only hits):** Under standard RRF (`rrf_k = 60`), 7 of the top 10 vector and keyword pages overlapped, pushing a page found *only* by BM25 down to rank 8 (`src/retrieve.py` docstring).
- **Fix 3:** Switched `hybrid=True` default fusion to **round-robin interleaving** (`interleave_hits`), reserving RRF (`merge_hits`) as an opt-in (`DOCUMIND_FUSION=rrf`) and for the rewrite-only path.

### Phase 4: Threshold Tuning & Unanswerable / Hallucination Handling
- **Challenge:** Distance thresholds alone cannot distinguish topically related unanswerable questions from answerable ones.
- **Observed Data (from Handoff & `eval/` JSON logs):**
  - On `tune.py` and the **10 related-unanswerable questions** (`eval/questions.json`), `MAX_DISTANCE = 0.75` refused **0/10** by distance alone (all top chunks were $\le 0.75$), yet the end-to-end Groq LLM (`eval/answers_report.json`) abstained on **10/10** (and **8/8** on an earlier subset in `eval/answers_unanswerable_075.json`).
  - On the **8 completely off-topic questions** (`eval/questions_offtopic.json`), `MAX_DISTANCE = 0.75` refused **7/8** (the photosynthesis question passed at `~0.663`), and the end-to-end LLM (`eval/answers_offtopic.json`) abstained on **8/8**.
  - On `eval/main_baseline.json` (23 answerable questions), `cited_expected_page` was **23/23**; on `eval/main_hybrid.json`, **22/23** (Q9 on Unit 5 application areas cited p. 58 instead of `[60, 2]`).
- **Parsing Fix:** Updated citation regex in `src/ask.py` to support both ASCII `[2]` and fullwidth `【2】` brackets emitted by models (`[\[\u3010](\d+)[\]\u3011]`).

### Phase 5: Full-Stack Generalization Upgrade (FastAPI + Streamlit + Multi-Format)
- **Changes Implemented:**
  - Removed blockchain/lecture-slide assumptions from `src/rewrite.py` and `src/llm.py`; preserved `GROQ_MODEL=openai/gpt-oss-20b`.
  - Extended `src/ingest.py` to `.pdf`, `.docx`, `.txt`, `.md`, `.csv` with normalized `location` metadata, stale-chunk cleanup on re-upload, and `list_documents` / `delete_document` APIs.
  - Added recursive separator-aware chunking (`1000` / `200`), `TOP_K = 6`, `DEFAULT_HYBRID = True`, `source_filter` across ChromaDB + BM25, and `filter_relevant_hits` combining safe floor (`MAX_DISTANCE = 0.78`) with relative score drop-off (`MAX_DISTANCE_DELTA = 0.25`).
  - Built `api.py` (FastAPI with CORS, `/health`, `/upload`, `/documents`, `/documents/{doc_name}`, `/ask`, `/docs`) and `app.py` (Streamlit UI).
- **Bugs Diagnosed & Fixed During Verification:**
  - *Slow API import:* Importing `sentence_transformers` at module top level caused ~111s combined import latency (`fastapi` 14.6s, `chromadb` 17.3s, `sentence_transformers` 79.2s); moved `SentenceTransformer` import inside lazy `_model()` in `src/embeddings.py`.
  - *Python < 3.12 f-string compatibility:* Extracted `_format_context()` in `src/llm.py` to eliminate nested escaped quotes inside an f-string expression.
  - *Automated & live verification:* `.\venv\Scripts\python.exe -m pytest -v` passed **10/10 tests** (`63.83s`, with `src.ask.generate_answer` mocked in the `/ask` API test); live probes of `uvicorn api:app` and `streamlit run app.py` returned HTTP `200` on `/health`, `/docs`, `/documents`, `/_stcore/health`, and `/`.

---

## 5. Known Limitations & Next Planned Upgrades

### Current Limitations & Edge Cases
1. **No OCR for scanned/image-only PDFs:** `pypdf` extracts embedded text only; image-only slides or scanned documents yield `0` chunks.
2. **Filename-based chunk IDs (`{source}-p{sec_idx}-c{i}`):** Two different files with the same filename share the same `source` metadata and overwrite each other on upload/delete.
3. **BM25 language & memory scaling:** `src/keyword.py` uses an English-oriented `[a-z0-9]+` tokenizer and loads all collection documents into an in-memory `BM25Index`.
4. **Refusal & citation heuristics:** `_is_refusal()` checks for an `"i don't know"` prefix rather than structured JSON output; when a non-refusal answer omits `[N]` brackets, `src/ask.py` falls back to returning all `relevant` hits as citations, which can over-attribute evidence.
5. **Post-upgrade benchmark gap:** Existing `eval/*.json` datasets only cover the 3 blockchain PDFs and have not yet been re-run under the new defaults (`CHUNK_SIZE=1000`, `TOP_K=6`, `MAX_DISTANCE=0.78`, `MAX_DISTANCE_DELTA=0.25`, `openai/gpt-oss-20b`) or across `.docx`/`.txt`/`.md`/`.csv` files.
6. **API security & concurrency:** `api.py` configures `allow_origins=["*"]` without authentication, and `upload_documents` runs synchronous embedding/ingestion inside an `async def` route (which can block the event loop during large uploads).

### Next Planned Upgrade: Step-by-Step Visual RAG Learning Website
The next planned evolution is transforming DocuMind into a **step-by-step visual RAG learning website** that lets learners inspect and experiment with each stage of the pipeline interactively. Key planned capabilities to build on top of the current architecture include:
- **Pipeline Stage Inspection Endpoints (Backend):** Expose intermediate artifacts per query/document—extracted raw sections, chunk boundary overlays, embedding vectors/2D similarity maps, separate Vector vs. BM25 ranked lists, RRF vs. interleaving fusion step-throughs, distance floor/drop-off pruning decisions, and the exact numbered prompt sent to the LLM.
- **Interactive Learning Frontend:** A visual, stage-by-stage UI (custom web frontend or multi-step interactive dashboard) allowing users to toggle chunk size, overlap, `top_k`, fusion mode, query rewriting, and distance thresholds in real time to see *why* a query succeeds, misses, or abstains.
- **Expanded Evaluation & Hygiene:** Maintain separate dev, validation, and untouched test sets across multiple document formats and track factual faithfulness and citation precision alongside Hit@K.
