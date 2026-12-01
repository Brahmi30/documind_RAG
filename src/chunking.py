"""
Chunking: recursive separator-aware splitting with overlap.

Design choices:
- Splits along natural boundaries first (paragraphs -> lines -> sentences -> clauses -> words)
  so dense prose stays coherent while slides and flat text still split cleanly.
- Overlap preserves context across chunk boundaries.
- Supports both paginated documents (PDF pages) and non-paginated sections
  (DOCX headings, Markdown headings, CSV row ranges, TXT blocks) via normalized
  `page` (1-based index) and `location` metadata.
"""
import re
from typing import Dict, List, Tuple

_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]


def _clean_text(text: str) -> str:
    """Normalize line endings and collapse excessive horizontal whitespace while keeping newlines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    # Collapse 3+ consecutive newlines down to paragraph breaks (\n\n)
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _recursive_split(text: str, chunk_size: int, seps: List[str]) -> List[str]:
    """Split text into atomic segments <= chunk_size using progressively finer separators."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    if not seps:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep = seps[0]
    rest_seps = seps[1:]

    if sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    if sep not in text:
        return _recursive_split(text, chunk_size, rest_seps)

    parts = text.split(sep)
    segments: List[str] = []
    current = ""

    for idx, part in enumerate(parts):
        # Keep sentence-ending punctuation attached to the preceding sentence
        piece = part + (sep if sep in (". ", "? ", "! ", "; ", ", ") and idx < len(parts) - 1 else "")
        piece = piece.strip()
        if not piece:
            continue

        joiner = "\n\n" if sep == "\n\n" else ("\n" if sep == "\n" else " ")
        candidate = f"{current}{joiner}{piece}".strip() if current else piece

        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                segments.append(current)
                current = ""
            if len(piece) <= chunk_size:
                current = piece
            else:
                sub = _recursive_split(piece, chunk_size, rest_seps)
                segments.extend(sub)

    if current:
        segments.append(current)
    return segments


def _tail_overlap(text: str, overlap: int) -> str:
    """Return up to `overlap` trailing characters aligned to a word/whitespace boundary."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text
    start = len(text) - overlap
    # Advance to the next whitespace so we don't start mid-word
    m = re.search(r"\s+", text[start:])
    if m and start + m.end() < len(text):
        return text[start + m.end() :].strip()
    return text[start:].strip()


def split_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Split text recursively into overlapping chunks of at most `chunk_size` characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    cleaned = _clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    # Use smaller atomic units (<= max(chunk_size // 2, chunk_size - overlap)) when possible
    # so overlap can be stitched cleanly without exceeding chunk_size.
    unit_limit = max(chunk_size - overlap, chunk_size // 2)
    segments = _recursive_split(cleaned, unit_limit, _SEPARATORS)

    chunks: List[str] = []
    current = ""

    for seg in segments:
        candidate = f"{current} {seg}".strip() if current else seg
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                prefix = _tail_overlap(current, overlap)
            else:
                prefix = ""

            with_prefix = f"{prefix} {seg}".strip() if prefix else seg
            if len(with_prefix) <= chunk_size:
                current = with_prefix
            else:
                # Fallback if prefix + seg exceeds chunk_size
                current = seg[:chunk_size].strip()

    if current:
        chunks.append(current)
    return chunks


def chunk_sections(
    sections: List[Tuple[int, str, str]],
    source: str,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> List[Dict]:
    """sections = [(section_index, location_label, text), ...] -> list of chunk dicts."""
    out: List[Dict] = []
    for sec_idx, location, text in sections:
        for i, piece in enumerate(split_text(text, chunk_size, overlap)):
            out.append(
                {
                    "id": f"{source}-p{sec_idx}-c{i}",
                    "text": piece,
                    "source": source,
                    "page": sec_idx,
                    "location": location,
                }
            )
    return out


def chunk_pages(
    pages: List[Tuple[int, str]],
    source: str,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> List[Dict]:
    """pages = [(page_number, text), ...] -> list of chunk dicts with normalized metadata."""
    sections = [(page_no, f"Page {page_no}", text) for page_no, text in pages]
    return chunk_sections(sections, source=source, chunk_size=chunk_size, overlap=overlap)
