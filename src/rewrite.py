"""
Domain-agnostic query expansion for very short questions.

Short queries (e.g., 2-5 words) give embedding models very little context.
When enabled, we ask Groq to restate the query as one self-contained search question,
then search with both versions and fuse the results.

On any failure (rate limit, missing key, empty/rambling reply), we silently fall back
to the original query and record the reason in STATS.
"""
import os
from functools import lru_cache

from dotenv import load_dotenv
from groq import Groq

from . import config

load_dotenv()

MAX_WORDS = 6
MAX_OUTPUT_WORDS = 40

SYSTEM_PROMPT = """Rewrite the user's short search query as ONE complete, self-contained question
for retrieving relevant passages from a document knowledge base.
Rules:
- Keep the original meaning and domain. Do NOT answer the question.
- Do NOT add facts, names, entities, or numbers that are not in the query.
- Expand an abbreviation only if it is unambiguous.
- Output only the rewritten question on a single line, nothing else."""


@lru_cache(maxsize=1)
def _client() -> Groq:
    return Groq(api_key=os.environ["GROQ_API_KEY"], timeout=15.0)


def is_short(query: str) -> bool:
    return len(query.split()) <= MAX_WORDS


STATS = {"attempts": 0, "expanded": 0, "fallbacks": {}, "examples": []}


def _fallback(reason: str, query: str) -> str:
    STATS["fallbacks"][reason] = STATS["fallbacks"].get(reason, 0) + 1
    return query


def expand_query(query: str) -> str:
    """Return a fuller version of a short query, or the original query on any problem."""
    STATS["attempts"] += 1
    try:
        resp = _client().chat.completions.create(
            model=config.GROQ_MODEL,
            temperature=0,
            max_tokens=80,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
        )
        text = (resp.choices[0].message.content or "").strip().strip('"').strip("'").strip()
    except Exception as e:
        return _fallback(f"error {type(e).__name__}: {str(e)[:90]}", query)
    if not text:
        return _fallback("empty reply", query)
    if "\n" in text:
        return _fallback("multi-line reply", query)
    if len(text.split()) > MAX_OUTPUT_WORDS:
        return _fallback("reply too long", query)
    STATS["expanded"] += 1
    STATS["examples"].append((query, text))
    return text
