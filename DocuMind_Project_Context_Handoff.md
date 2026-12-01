# DocuMind --- Project Context, Implementation Status, and Review Handoff

**Last updated:** 1 December 2026\
**Purpose:** This document captures the current state of DocuMind so
another AI assistant (Claude) can continue reviewing the actual project
without making assumptions or asking me to repeat the background.

------------------------------------------------------------------------

## 1. Project overview

**DocuMind** is a Python-based Retrieval-Augmented Generation (RAG)
application for asking questions about documents. The current
implementation supports **text-extractable PDF files**.

At a high level:

1.  Extract text from PDF pages.
2.  Split the text into overlapping chunks.
3.  Convert each chunk into an embedding.
4.  Store chunks and embeddings in ChromaDB.
5.  Retrieve relevant chunks for a user's question.
6.  Optionally expand/rewrite the query and/or combine vector search
    with BM25 keyword search.
7.  Pass retrieved passages to an LLM through Groq.
8.  Return an answer and source/page citations, or abstain when the
    system decides the documents do not contain the answer.
9.  Evaluate retrieval and end-to-end answering using labelled
    questions.

The aim is to build a working project that I understand deeply enough to
explain and defend in AIML engineering interviews. Please review the
real implementation and be honest about its limitations. Do not describe
it as production-ready or claim capabilities that are not implemented.

## 2. Technology stack

  ------------------------------------------------------------------------------
  Area                                Current implementation
  ----------------------------------- ------------------------------------------
  Language                            Python

  PDF extraction                      `pypdf`

  Chunking                            Custom character-based chunking

  Embedding model                     `sentence-transformers/all-MiniLM-L6-v2`

  Embedding library                   `sentence-transformers`

  Vector database                     ChromaDB with persistent storage

  Vector distance                     Cosine distance

  Keyword retrieval                   Custom BM25 implementation

  LLM provider                        Groq API

  Current generation model            `llama-3.1-8b-instant` (configurable
                                      through `GROQ_MODEL`)

  Evaluation                          Custom Python evaluation scripts and
                                      labelled JSON questions
  ------------------------------------------------------------------------------

**Important:** There is no confirmed use of LangChain in the reviewed
implementation. Do not add LangChain to the stack or project description
unless the actual code shows it.

## 3. Current configuration

The reviewed `src/config.py` contains these defaults:

``` python
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DB_PATH = "chroma_db"
DEFAULT_COLLECTION = "documind"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4
MAX_DISTANCE = 0.75
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
```

-   Chunk size is 800 characters, with 150 characters of overlap.
-   Retrieval returns 4 chunks by default.
-   `MAX_DISTANCE = 0.75` is used as a cosine-distance cutoff. Lower
    cosine distance means a closer vector match.
-   The threshold is a heuristic, not proof that a passage answers the
    question. It needs calibration against representative answerable and
    unanswerable examples.

## 4. Implementation status by component

### 4.1 PDF ingestion --- `src/ingest.py`

Reviewed implementation:

-   Reads PDF pages with `PdfReader`.
-   Extracts each page's text using `page.extract_text()`.
-   Calls the chunking function while preserving page numbers.
-   Embeds the chunks.
-   Upserts IDs, text, embeddings, and metadata into a persistent
    ChromaDB collection.
-   Metadata includes source filename and page number.
-   CLI scans the data directory for `*.pdf` and supports chunk-size,
    overlap, and collection options.

**Status:** Implemented for text-extractable PDFs.

**Limitations / issues identified:**

1.  Scanned/image-only PDFs are not handled because OCR is not
    implemented.
2.  DOCX, TXT, and other formats are not implemented yet.
3.  Re-ingestion may leave stale chunks: `upsert` updates IDs that are
    still present, but does not delete old IDs that are no longer
    generated when a document changes or chunking settings change.
4.  Chunk IDs use source filename, page number, and chunk index. Two
    different files with the same filename could collide if stored in
    the same collection.
5.  PDF text extraction quality depends on the structure of the source
    PDF.

Do not claim OCR or multi-format document support.

### 4.2 Chunking --- `src/chunking.py`

Reviewed behavior:

-   Normalizes whitespace.
-   Splits text into chunks of the configured character length.
-   Uses overlap between consecutive chunks.
-   Attempts to split near a space in the latter part of a chunk so it
    is less likely to cut a word in half.
-   Processes each PDF page separately so each chunk can retain a page
    number.
-   Chunk IDs follow a pattern similar to `{source}-p{page}-c{index}`.

**Status:** Implemented.

**Trade-offs:**

-   Character-based chunking is simple, but it is not token-based.
-   Processing pages separately makes page citations straightforward,
    but a paragraph or explanation spanning two pages can be split.
-   Chunk size and overlap should be tested rather than changed without
    evaluation.

### 4.3 Embeddings --- `src/embeddings.py`

Reviewed implementation:

``` python
@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL)

def embed(texts):
    return _model().encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False
    ).tolist()
```

**Status:** Implemented.

Good points:

-   Model is loaded lazily and cached.
-   Embeddings are normalized.
-   The same embedding function is used for document and query
    embeddings in the reviewed retrieval flow.

Important compatibility note: changing the embedding model requires
re-embedding documents into a fresh or properly rebuilt collection. Do
not mix vectors from different embedding models in the same collection.

### 4.4 Vector retrieval, query rewriting, and hybrid retrieval --- `src/retrieve.py`

Reviewed behavior:

-   Embeds the user's query.
-   Performs ChromaDB vector search.
-   Can optionally call query expansion/rewrite logic from
    `src.rewrite`.
-   Can optionally perform BM25 keyword retrieval using the original
    query.
-   Can combine result lists using either:
    -   round-robin interleaving, or
    -   Reciprocal Rank Fusion (RRF).
-   RRF uses a constant of 60 in the reviewed implementation.
-   A helper fills in cosine distances for keyword-only results by
    comparing normalized embeddings.
-   Hybrid retrieval searches more candidates than the final requested
    `k` (reviewed depth is at least 10).

**Status:** Vector retrieval is implemented. Rewrite and hybrid paths
are present in the retrieval code, but the exact rewrite implementation
still needs review.

**Modes that should be compared experimentally:**

1.  Vector-only.
2.  Vector + query rewrite.
3.  Vector + BM25 hybrid using interleaving.
4.  Vector + BM25 hybrid using RRF.
5.  Hybrid + rewrite, if the implementation supports the intended
    combination.

**Review notes:**

-   Interleaving is not a relevance-score-based fusion method; it
    alternates ranked results. It may help diversity but can also move
    less relevant results upward.
-   RRF uses ranks rather than the original similarity scores.
-   Compare fusion approaches on exactly the same evaluation questions.
-   The distance-filling helper assumes normalized embeddings.
-   Empty retrieval results should be handled safely.

### 4.5 BM25 keyword search --- `src/keyword.py`

Reviewed implementation:

-   Custom BM25 implementation.
-   Uses lowercasing and an English-oriented `[a-z0-9]+` tokenizer.
-   Removes stopwords and applies simple plural normalization.
-   Uses `k1 = 1.5` and `b = 0.75`.
-   Caches collection data in memory.

**Status:** Implemented as a basic keyword-retrieval baseline.

**Limitations / issues:**

1.  The tokenizer is English-oriented and will not properly support
    arbitrary non-English scripts.
2.  The cache may become stale if documents are ingested again in the
    same running process.
3.  Loading all collection documents may become memory-heavy for a large
    collection.
4.  Simple plural normalization is not a full linguistic stemmer or
    lemmatizer.

### 4.6 Answer generation --- `src/llm.py`

Latest reviewed implementation:

-   Builds a context string from retrieved passages.
-   Numbers each passage as `[1]`, `[2]`, etc.
-   Includes source filename and page number alongside each passage.
-   Calls Groq using `GROQ_API_KEY` from the environment.
-   Uses the configured model, currently `llama-3.1-8b-instant`.
-   Sends a system prompt instructing the LLM to:
    -   use only the supplied context,
    -   return the exact refusal sentence if the passages do not contain
        the answer,
    -   avoid outside knowledge and invented facts,
    -   be concise,
    -   cite passages using `[1]`, `[2]`, etc.
-   Uses temperature `0.1`.
-   Returns the model's response text.

**Status:** Implemented; prompt and API call reviewed.

**Limitations / improvements to consider after evaluation:**

-   A grounding prompt reduces the risk of unsupported answers but
    cannot guarantee faithfulness.
-   Temperature 0.1 does not guarantee factual correctness.
-   Explicit handling for API errors, empty responses, and `None`
    content is not evident in the reviewed function.
-   A maximum completion-token setting is not explicitly configured in
    the reviewed call.
-   The comment says Gemini could be substituted later, but that should
    not be assumed to be a one-file change without checking
    provider-specific request formats, configuration, and response
    handling.

### 4.7 End-to-end answering and citations --- `src/ask.py`

Reviewed flow:

1.  Reads rewrite/hybrid settings from arguments or environment
    variables:
    -   `DOCUMIND_REWRITE=1`
    -   `DOCUMIND_HYBRID=1`
2.  Calls `retrieve`.
3.  Optionally prints source, page, and distance information in debug
    mode.
4.  Filters retrieved hits using `MAX_DISTANCE`.
5.  If no relevant hits remain, returns:
    -   `I don't know based on the provided documents.`
    -   an empty citation list.
6.  Otherwise passes the original user question and relevant passages to
    the generation function.
7.  Detects an LLM refusal using a string-prefix check.
8.  Parses passage-number citations and maps them back to source/page
    metadata.

**Status:** Main RAG answering flow is implemented and reviewed.

**Important issues identified:**

-   Refusal detection based on the answer starting with a particular
    phrase is fragile.
-   Citation parsing should be verified against the exact source file
    and tested with valid, invalid, and multiple citation numbers.
-   If the LLM does not provide a parseable citation, the current
    fallback can assign all relevant passages as citations. This can
    make the citation list look more explicit than the model's actual
    response.
-   Handle empty results and any `None` distances safely.
-   The distance threshold is a heuristic and does not establish whether
    the retrieved passage actually contains the answer.

## 5. Evaluation implementation

### 5.1 Retrieval evaluation --- `eval/run_eval.py`

Reviewed behavior:

-   Loads labelled questions from a JSON file.
-   Answerable questions include expected source and page information.
-   Unanswerable questions are marked with `answerable: false`.
-   Retrieves the top-k passages.
-   Calculates Hit@K based on whether the expected source/page appears
    in the retrieved results.
-   Records the distance of the correct chunk when found.
-   Has threshold-related checks for answerable and unanswerable
    questions.

**Status:** Basic retrieval evaluation is implemented.

**Metric limitations:**

-   Hit@K only checks whether the expected source/page appears somewhere
    in the top K; it does not reward a better rank.
-   The reviewed `wrongly_refused` calculation uses the correct chunk's
    distance. The actual answering flow filters all retrieved hits using
    the threshold, so end-to-end refusal behavior should be evaluated
    directly as well.
-   For unanswerable questions, a distance threshold check measures the
    threshold behavior, not semantic answerability.
-   Empty retrieval needs safe handling.

Potential future retrieval metrics, if relevance labels are available:

-   MRR (Mean Reciprocal Rank)
-   Precision@K
-   Recall@K
-   nDCG@K
-   Retrieval latency

### 5.2 End-to-end answer evaluation --- `eval/run_answers.py`

Reviewed behavior:

-   Calls the main `answer()` function.
-   Can run answerable, unanswerable, or all questions.
-   Saves answers, citations, and errors.
-   Detects abstention by checking whether the answer starts with an "I
    don't know" phrase.
-   For answerable questions, checks whether a citation matches the
    expected source/page.

**Status:** End-to-end evaluation script is implemented.

**Important limitation:** A citation matching the expected page does not
prove the answer is factually correct or fully supported by that page.
Manual answer review is still needed.

Future answer-quality dimensions:

-   Factual correctness
-   Faithfulness to retrieved evidence
-   Answer relevance
-   Completeness
-   Citation precision and citation recall
-   Correct refusal rate on unanswerable questions
-   Wrong abstention rate on answerable questions
-   API/error rate and latency

Start with manual review and a clear rubric before relying on an
automated LLM judge or a framework such as RAGAS.

## 6. Evaluation results observed so far

The following numbers are from the evaluation logs shared during the
project review. They are observations from the current
datasets/configuration, not guarantees of general performance.

### 6.1 Main retrieval evaluation

  Mode            Answerable questions           Hit@4
  ------------- ---------------------- ---------------
  Vector-only                       25   24/25 (96.0%)
  Hybrid                            25   24/25 (96.0%)

-   Both modes missed the question: **"When not blockchain?"**
-   The closest chunk distance for that miss was approximately `0.372`.
-   For the 24 correctly retrieved questions, the reported correct-chunk
    distance median was approximately `0.371`, with maximum `0.559`.

### 6.2 Main unanswerable evaluation

-   10 unanswerable questions were included.
-   The threshold-only check refused 0/10 because their best retrieved
    distances were within the configured threshold.
-   However, the separate end-to-end answer run reported that the LLM
    abstained on 10/10.

**Interpretation:** Do not confuse threshold-based refusal with the
LLM's prompt-based decision to abstain. The LLM abstaining on these
examples does not mean the distance threshold successfully detected
them.

### 6.3 Off-topic evaluation

There were 8 off-topic/unanswerable questions.

-   Threshold-only check refused 7/8.
-   The photosynthesis question passed the threshold with a best
    distance around `0.663`.
-   The end-to-end answer run reported abstention on 8/8.

Again, end-to-end abstention and threshold refusal are separate
behaviors.

### 6.4 Held-out/validation evaluation

An 11-question answerable set was tested.

  Mode                    Hit@4
  ------------- ---------------
  Vector-only     10/11 (90.9%)
  Hybrid           11/11 (100%)

Additional observations:

-   Vector-only correct-chunk distance median: approximately `0.386`;
    maximum `0.734`.
-   Hybrid correct-chunk distance median: approximately `0.409`; maximum
    `0.734`.
-   Vector-only end-to-end run wrongly abstained on 1 question and cited
    the expected page on 10.
-   Hybrid end-to-end run wrongly abstained on 0 and cited the expected
    page on 11.

**Evaluation hygiene warning:** This 11-question set has already been
used to compare/select retrieval behavior. It should now be treated as a
validation set, not as a final untouched test set. Create a new test set
that is not used for tuning.

### 6.5 What these results do and do not establish

They establish that the current system can retrieve expected
source/pages for many examples in the existing small evaluation sets,
and that the end-to-end model abstained on the tested unanswerable
examples.

They do **not** yet establish:

-   General performance on unseen documents or broad question types.
-   Factual correctness of generated answers.
-   Full faithfulness to the retrieved passages.
-   Citation precision (whether every citation genuinely supports the
    claim).
-   Reliable semantic detection of unanswerable questions.
-   Production readiness or scalability.

## 7. Known issues and technical debt

Prioritize these based on impact and verify them against the latest
working tree before changing code:

1.  **Stale chunks on re-ingestion:** old chunk IDs are not removed when
    a document is replaced or produces fewer chunks.
2.  **Potential filename collisions:** IDs based only on
    filename/page/chunk index can collide for same-named documents.
3.  **Threshold calibration:** `MAX_DISTANCE = 0.75` needs a principled
    evaluation; similarity distance alone is not answerability.
4.  **Citation fallback:** returning all relevant chunks when the LLM
    did not cite any can overstate citation evidence.
5.  **Fragile refusal detection:** string-prefix matching is not a
    robust structured status.
6.  **API/error handling:** generation should handle API failures and
    empty responses explicitly.
7.  **BM25 tokenizer:** English-oriented tokenizer limits
    multilingual/non-English retrieval.
8.  **BM25 cache invalidation:** cache can become stale after ingestion.
9.  **Chunking trade-offs:** page-boundary splitting and character-based
    chunking should be evaluated.
10. **Evaluation quality:** current Hit@K and citation-presence checks
    are not enough to assess answer quality.

Do not fix all these at once. First inspect the complete code and
establish a reproducible baseline, then change one thing at a time and
compare results.

## 8. Current review progress and immediate next step

The following files have been reviewed in the ongoing mentoring/review
conversation:

-   `src/config.py`
-   `src/ingest.py`
-   `src/chunking.py`
-   `src/embeddings.py`
-   `src/keyword.py`
-   `src/retrieve.py`
-   `src/ask.py`
-   `src/llm.py`
-   `eval/run_eval.py`
-   `eval/run_answers.py`
-   Evaluation logs shared by me

**Still pending:** `src/rewrite.py` has not yet been provided/reviewed.
The exact query-expansion prompt, model/API dependency, conditions for
rewriting, error fallback, and effect on retrieval are therefore not yet
confirmed.

### Immediate next step

I should share the complete current `src/rewrite.py`. Review it line by
line and explain:

-   What it does and why query rewriting is used.
-   How it decides whether a question is short or needs expansion.
-   What model/provider it calls, if any.
-   The exact prompt and output format.
-   Whether it preserves important names, technical terms, and question
    intent.
-   What happens if the rewrite call fails or returns an empty/poor
    query.
-   Whether it makes extra API calls and how to make experiments
    reproducible.

After that, summarize the complete actual pipeline and move to a
controlled evaluation plan.

## 9. Recommended next-phase workflow

Please guide me one step at a time. Suggested sequence:

### Phase A --- Finish code review

1.  Review `src/rewrite.py`.
2.  Confirm the exact current behavior of all retrieval modes.
3.  Check the actual CLI and environment-variable wiring.
4.  Identify any mismatches between code, logs, and project claims.

### Phase B --- Freeze a fair evaluation baseline

1.  Inspect the current evaluation question file and its labels.
2.  Separate development/validation questions from a fresh untouched
    final test set.
3.  Include several categories:
    -   Answerable questions with direct evidence.
    -   Answerable questions requiring multiple passages.
    -   Partially answerable questions.
    -   Topically related but unanswerable questions.
    -   Completely off-topic questions.
4.  Ensure expected source/page and expected evidence are labelled
    consistently.
5.  Record the exact code version, configuration, collection, and
    question set for every run.

### Phase C --- Compare retrieval methods

Run the same fixed validation questions with controlled settings:

-   Vector-only.
-   Vector + rewrite.
-   Hybrid + interleaving.
-   Hybrid + RRF.
-   Hybrid + rewrite, if appropriate.

Compare retrieval metrics and latency. Do not change multiple settings
at once.

### Phase D --- Evaluate generated answers

Manually inspect a representative sample and grade:

-   Is the answer correct?
-   Is every factual claim supported by the retrieved text?
-   Does it answer the actual question?
-   Is it complete enough?
-   Do citations point to passages that support the claims?
-   Does it abstain when evidence is insufficient?
-   Does it avoid abstaining when evidence is present?

Keep threshold-based refusal, LLM refusal, and API errors as separate
outcomes.

### Phase E --- Make targeted improvements

Only after a baseline is recorded:

-   Fix stale chunk replacement and ID collisions.
-   Improve citation handling and refusal status.
-   Add robust API/empty-response handling.
-   Calibrate the distance threshold using validation data.
-   Consider BM25 tokenizer/cache improvements.
-   Test chunk-size/overlap or embedding alternatives only if the
    evaluation indicates a need.

Re-run the same evaluation after each meaningful change and report both
improvements and regressions.

## 10. How I want Claude to work with me

Please follow these instructions:

1.  **Act as a senior AIML engineer and a patient technical mentor.**
2.  Explain concepts in beginner-friendly language, but retain correct
    technical terminology so I can use it in interviews.
3.  Work from the actual code and outputs I share. Do not invent files,
    functions, results, or implementation details.
4.  Do not assume a feature exists just because it is common in RAG
    projects.
5.  Do not rewrite the project immediately. First explain and review the
    existing code.
6.  Proceed one step at a time. Avoid giving me a huge list of changes
    before we understand the current behavior.
7.  When identifying an issue, explain:
    -   what the code currently does,
    -   why it may be a problem,
    -   how serious it is,
    -   how to verify it,
    -   and only then how to fix it.
8.  Do not make several unrelated changes at once. Prefer one controlled
    experiment/change at a time.
9.  Be honest about weak results and limitations. Do not inflate metrics
    or call a small validation set a final test.
10. Help me understand every important design decision well enough to
    explain it in an AIML interview.
11. When suggesting resume or interview wording, keep it technically
    accurate and do not overclaim.
12. Ask me for the next specific file or output needed instead of asking
    me to resend everything.

### Start here

First, acknowledge this handoff and ask me to share the current
`src/rewrite.py`. Do not start changing code until that file and the
remaining relevant behavior have been reviewed.
