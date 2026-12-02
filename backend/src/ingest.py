"""
Multi-format document ingestion into ChromaDB (.pdf, .docx, .txt, .md, .csv).

CLI usage:
    python -m src.ingest
    python -m src.ingest --data-dir data --chunk-size 1000 --overlap 200 --collection documind
"""
import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Tuple

import chromadb
from pypdf import PdfReader

from . import config
from .chunking import chunk_sections
from .embeddings import embed

Section = Tuple[int, str, str]  # (1-based index, human-readable location, text)


def _read_text_with_fallback(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def read_pdf(path: Path) -> List[Section]:
    """Return [(page_number, 'Page N', text), ...]."""
    reader = PdfReader(str(path))
    return [
        (i + 1, f"Page {i + 1}", page.extract_text() or "")
        for i, page in enumerate(reader.pages)
    ]


def read_docx(path: Path) -> List[Section]:
    """Extract DOCX paragraphs and tables grouped by headings into normalized sections."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    sections: List[Section] = []
    current_label = "Document"
    buffer: List[str] = []

    def flush() -> None:
        nonlocal buffer
        body = "\n".join(buffer).strip()
        if body:
            sections.append((len(sections) + 1, current_label, body))
        buffer = []

    for child in doc.element.body:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name or "") if para.style else ""
            if style_name.lower().startswith("heading"):
                flush()
                current_label = f"Section: {text[:60]}"
                buffer.append(text)
            else:
                buffer.append(text)
        elif tag == "tbl":
            table = Table(child, doc)
            rows_text = []
            for row in table.rows:
                cells = [" ".join(cell.text.split()) for cell in row.cells]
                if any(cells):
                    rows_text.append(" | ".join(cells))
            if rows_text:
                buffer.append("\n".join(rows_text))

    flush()
    return sections


def read_md(path: Path) -> List[Section]:
    """Extract Markdown content grouped by ATX headings."""
    raw = _read_text_with_fallback(path)
    lines = raw.splitlines()
    sections: List[Section] = []
    current_label = "Document"
    buffer: List[str] = []

    def flush() -> None:
        nonlocal buffer
        body = "\n".join(buffer).strip()
        if body:
            sections.append((len(sections) + 1, current_label, body))
        buffer = []

    heading_re = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")
    for line in lines:
        m = heading_re.match(line.strip())
        if m:
            flush()
            heading = m.group(1).strip()
            current_label = f"Section: {heading[:60]}"
            buffer.append(heading)
        else:
            buffer.append(line)

    flush()
    return sections


def read_txt(path: Path, lines_per_section: int = 40) -> List[Section]:
    """Extract plain text grouped into line-range sections for clear citations."""
    raw = _read_text_with_fallback(path)
    lines = raw.splitlines()
    if not any(line.strip() for line in lines):
        return []

    sections: List[Section] = []
    total = len(lines)
    for start in range(0, total, lines_per_section):
        end = min(start + lines_per_section, total)
        block = "\n".join(lines[start:end]).strip()
        if block:
            label = f"Lines {start + 1}-{end}" if total > lines_per_section else "Document"
            sections.append((len(sections) + 1, label, block))
    return sections


def read_csv(path: Path, rows_per_section: int = 20) -> List[Section]:
    """Format CSV rows with column names and group them into row-range sections."""
    raw = _read_text_with_fallback(path)
    rows = list(csv.reader(raw.splitlines()))
    if not rows:
        return []

    headers = [h.strip() for h in rows[0]]
    data_rows = rows[1:] if len(rows) > 1 else []

    if not data_rows:
        return [(1, "Header", " | ".join(h for h in headers if h))]

    sections: List[Section] = []
    for start in range(0, len(data_rows), rows_per_section):
        batch = data_rows[start : start + rows_per_section]
        formatted_lines = []
        for offset, row in enumerate(batch, start=start + 1):
            if not any(cell.strip() for cell in row):
                continue
            pairs = []
            for idx, val in enumerate(row):
                val_clean = " ".join(val.split())
                if not val_clean:
                    continue
                col_name = headers[idx] if idx < len(headers) and headers[idx] else f"col_{idx + 1}"
                pairs.append(f"{col_name}: {val_clean}")
            if pairs:
                formatted_lines.append(f"Row {offset}: " + " | ".join(pairs))

        if formatted_lines:
            end_row = start + len(batch)
            sections.append((len(sections) + 1, f"Rows {start + 1}-{end_row}", "\n".join(formatted_lines)))
    return sections


def read_document(path: Path) -> List[Section]:
    """Dispatch document extraction based on file extension."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return read_pdf(path)
    if ext == ".docx":
        return read_docx(path)
    if ext == ".md":
        return read_md(path)
    if ext == ".txt":
        return read_txt(path)
    if ext == ".csv":
        return read_csv(path)
    raise ValueError(f"Unsupported file type: {ext}. Supported: {', '.join(config.SUPPORTED_EXTENSIONS)}")


def get_collection(name: str = config.DEFAULT_COLLECTION):
    client = chromadb.PersistentClient(path=config.DB_PATH)
    return client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})


def _delete_source_chunks(col, source_name: str) -> int:
    existing = col.get(where={"source": source_name}, include=[])
    ids = existing.get("ids") or []
    if ids:
        col.delete(ids=ids)
    return len(ids)


def ingest_file(
    path: Path,
    collection_name: str = config.DEFAULT_COLLECTION,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> int:
    """Ingest a supported document into ChromaDB, replacing any stale chunks for the same filename."""
    sections = read_document(path)
    chunks = chunk_sections(sections, source=path.name, chunk_size=chunk_size, overlap=overlap)
    col = get_collection(collection_name)

    # Remove stale chunks if this file was previously ingested
    _delete_source_chunks(col, path.name)

    from .keyword import invalidate_cache

    if not chunks:
        invalidate_cache(collection_name)
        print(f"  ! no extractable text in {path.name}")
        return 0

    batch_size = 200
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c["text"] for c in batch]
        col.upsert(
            ids=[c["id"] for c in batch],
            documents=texts,
            embeddings=embed(texts),
            metadatas=[
                {"source": c["source"], "page": c["page"], "location": c["location"]}
                for c in batch
            ],
        )

    invalidate_cache(collection_name)
    return len(chunks)


def ingest_pdf(path: Path, collection_name: str, chunk_size: int, overlap: int) -> int:
    """Backward-compatible alias for PDF ingestion."""
    return ingest_file(path, collection_name=collection_name, chunk_size=chunk_size, overlap=overlap)


def list_documents(
    collection_name: str = config.DEFAULT_COLLECTION,
    data_dir: str = config.DATA_DIR,
) -> List[Dict]:
    """Return all documents currently indexed in the collection with chunk counts."""
    col = get_collection(collection_name)
    res = col.get(include=["metadatas"])
    counts: Dict[str, int] = {}
    for meta in res.get("metadatas") or []:
        src = meta.get("source")
        if src:
            counts[src] = counts.get(src, 0) + 1

    data_path = Path(data_dir)
    docs = []
    for src in sorted(counts.keys(), key=str.lower):
        file_path = data_path / src
        docs.append(
            {
                "source": src,
                "chunks": counts[src],
                "file_type": Path(src).suffix.lower() or "unknown",
                "on_disk": file_path.exists(),
                "size_bytes": file_path.stat().st_size if file_path.exists() else None,
            }
        )
    return docs


def delete_document(
    source_name: str,
    collection_name: str = config.DEFAULT_COLLECTION,
    data_dir: str = config.DATA_DIR,
) -> Dict:
    """Remove a document's chunks from ChromaDB and its saved file from disk if present."""
    col = get_collection(collection_name)
    removed_chunks = _delete_source_chunks(col, source_name)

    from .keyword import invalidate_cache

    invalidate_cache(collection_name)

    file_path = Path(data_dir) / Path(source_name).name
    removed_file = False
    if file_path.exists() and file_path.is_file():
        file_path.unlink()
        removed_file = True

    return {
        "source": source_name,
        "chunks_removed": removed_chunks,
        "file_removed": removed_file,
        "existed": removed_chunks > 0 or removed_file,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=config.DATA_DIR)
    ap.add_argument("--collection", default=config.DEFAULT_COLLECTION)
    ap.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    ap.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    args = ap.parse_args()

    data_path = Path(args.data_dir)
    files = sorted(
        p for p in data_path.iterdir()
        if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS
    ) if data_path.exists() else []

    if not files:
        print(f"No supported documents found in ./{args.data_dir}.")
        return
    for f in files:
        n = ingest_file(f, args.collection, args.chunk_size, args.overlap)
        print(f"{f.name}: {n} chunks")
    print(f"Collection '{args.collection}' now holds {get_collection(args.collection).count()} chunks.")


if __name__ == "__main__":
    main()
