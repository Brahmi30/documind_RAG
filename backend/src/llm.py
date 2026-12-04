
"""Domain-agnostic LLM answer generation using Groq."""

import os
from functools import lru_cache
from typing import Dict, List, Tuple

from dotenv import load_dotenv
from groq import Groq

from . import config

load_dotenv()

SYSTEM_PROMPT = """You are DocuMind, a precise document question-answering assistant.
Answer the user's question using ONLY the numbered context passages provided below.

Rules:
1. Grounding: Every claim in your answer must be directly supported by the provided context passages. Do not use outside knowledge, assumptions, or extrapolated facts.
2. Refusal: If the provided passages do not contain enough information to answer the question, reply with this exact sentence and nothing else:
"I don't know based on the provided documents."
3. Citations: Cite supporting passages inline using their bracketed numbers like [1] or [2]. Multiple sources can be cited like [1][3].
4. Clarity: Be concise, accurate, and use clean markdown formatting (such as bullet points) when helpful."""


@lru_cache(maxsize=1)
def _client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set in the environment or .env file."
        )
    return Groq(api_key=api_key, timeout=30.0)


def _format_context(hits: List[Dict]) -> str:
    blocks = []

    for i, h in enumerate(hits, start=1):
        loc = h.get("location") or f"Page {h.get('page', 1)}"
        blocks.append(
            f"[{i}] (source: {h['source']}, {loc})\n{h['text']}"
        )

    return "\n\n".join(blocks)


def build_messages(question: str, hits: List[Dict]) -> List[Dict]:
    """Build the exact messages that will be sent to Groq."""

    context = _format_context(hits)

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}",
        },
    ]


def generate_answer_with_prompt(
    question: str,
    hits: List[Dict],
) -> Tuple[str, str]:
    """
    Generate an answer and return the exact prompt used.

    Returns:
        (generated_answer, formatted_prompt)
    """

    messages = build_messages(question, hits)

    resp = _client().chat.completions.create(
        model=config.GROQ_MODEL,
        temperature=0.1,
        max_tokens=1024,
        messages=messages,
    )

    content = resp.choices[0].message.content

    if not content or not content.strip():
        raise RuntimeError("Groq returned an empty response.")

    prompt = (
        f"SYSTEM:\n{messages[0]['content']}\n\n"
        f"USER:\n{messages[1]['content']}"
    )

    return content.strip(), prompt


def generate_answer(question: str, hits: List[Dict]) -> str:
    """Existing interface used by the normal DocuMind pipeline."""

    answer, _ = generate_answer_with_prompt(question, hits)
    return answer
