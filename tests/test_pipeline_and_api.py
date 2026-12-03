import asyncio

import httpx
import pytest
from docx import Document

import backend.api as api
from backend.src import config
from backend.src.ask import NOT_FOUND, filter_relevant_hits
from backend.src.chunking import split_text
from backend.src.ingest import delete_document, ingest_file, list_documents
from backend.src.retrieve import retrieve


@pytest.fixture()
def isolated_storage(tmp_path, monkeypatch):
    db_dir = tmp_path / "chroma_test"
    data_dir = tmp_path / "data_test"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "DB_PATH", str(db_dir))
    monkeypatch.setattr(config, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(config, "DEFAULT_COLLECTION", "documind_test")
    from backend.src.keyword import invalidate_cache

    invalidate_cache()
    return data_dir


def test_recursive_chunking_preserves_paragraphs():
    text = ("Paragraph one has details about architecture.\n\n"
            "Paragraph two explains deployment and scaling.")
    chunks = split_text(text, chunk_size=60, overlap=10)
    assert len(chunks) >= 2
    assert all(len(c) <= 60 for c in chunks)


def test_filter_relevant_hits_floor_and_dropoff():
    hits = [
        {"id": "1", "distance": 0.25},
        {"id": "2", "distance": 0.40},
        {"id": "3", "distance": 0.65},  # > 0.25 + 0.25 = 0.50 -> pruned
    ]
    kept = filter_relevant_hits(hits, max_distance=0.78, max_delta=0.25)
    assert [h["id"] for h in kept] == ["1", "2"]

    far_hits = [{"id": "9", "distance": 0.85}]
    assert filter_relevant_hits(far_hits, max_distance=0.78, max_delta=0.25) == []


def test_multiformat_ingest_filter_and_delete(isolated_storage):
    md_file = isolated_storage / "notes.md"
    md_file.write_text("# Architecture\nDocuMind uses hybrid vector and BM25 search.\n", encoding="utf-8")

    csv_file = isolated_storage / "metrics.csv"
    csv_file.write_text("service,port\napi,8000\nui,8501\n", encoding="utf-8")

    txt_file = isolated_storage / "readme.txt"
    txt_file.write_text("FastAPI serves REST endpoints for document Q&A.\n", encoding="utf-8")

    docx_file = isolated_storage / "policy.docx"
    doc = Document()
    doc.add_heading("Leave Policy", level=1)
    doc.add_paragraph("Employees receive 20 days of annual paid leave.")
    doc.save(str(docx_file))

    assert ingest_file(md_file, collection_name=config.DEFAULT_COLLECTION) >= 1
    assert ingest_file(csv_file, collection_name=config.DEFAULT_COLLECTION) >= 1
    assert ingest_file(txt_file, collection_name=config.DEFAULT_COLLECTION) >= 1
    assert ingest_file(docx_file, collection_name=config.DEFAULT_COLLECTION) >= 1

    docs = list_documents(collection_name=config.DEFAULT_COLLECTION, data_dir=str(isolated_storage))
    assert {d["source"] for d in docs} == {"notes.md", "metrics.csv", "readme.txt", "policy.docx"}

    # Re-ingest smaller content and ensure stale chunks are removed
    txt_file.write_text("Updated short note.", encoding="utf-8")
    assert ingest_file(txt_file, collection_name=config.DEFAULT_COLLECTION) == 1

    # Filtered retrieval returns only the requested document
    filtered_hits = retrieve(
        "How many days of annual leave?",
        k=4,
        collection=config.DEFAULT_COLLECTION,
        hybrid=True,
        source_filter="policy.docx",
    )
    assert filtered_hits
    assert all(h["source"] == "policy.docx" for h in filtered_hits)

    # Delete a document
    del_res = delete_document("metrics.csv", collection_name=config.DEFAULT_COLLECTION, data_dir=str(isolated_storage))
    assert del_res["existed"] is True
    assert not csv_file.exists()


def test_fastapi_endpoints_end_to_end(isolated_storage, monkeypatch):
    # Mock LLM generation to verify /ask wiring and citation formatting offline
    monkeypatch.setattr("src.ask.generate_answer", lambda q, hits: "Run `uvicorn api:app` on port 8000 [1].")

    async def _exercise():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            docs_swagger = await client.get("/docs")
            assert docs_swagger.status_code == 200

            # Upload a markdown document
            resp = await client.post(
                "/upload",
                files={"files": ("guide.md", b"# Setup\nRun uvicorn api:app on port 8000.\n", "text/markdown")},
            )
            assert resp.status_code == 200
            assert resp.json()["total_chunks_added"] >= 1

            # List documents
            docs_resp = await client.get("/documents")
            assert docs_resp.status_code == 200
            assert any(d["source"] == "guide.md" for d in docs_resp.json()["documents"])

            # Ask scoped question
            ask_resp = await client.post(
                "/ask",
                json={"question": "What port does uvicorn run on?", "source_filter": "guide.md"},
            )
            assert ask_resp.status_code == 200
            body = ask_resp.json()
            assert body["answerable"] is True
            assert body["citations"][0]["source"] == "guide.md"
            assert body["citations"][0]["location"].startswith("Section:")

            # Off-topic question should be refused by distance threshold without calling LLM
            offtopic = await client.post(
                "/ask",
                json={"question": "What is the chemical formula of chlorophyll photosynthesis?"},
            )
            assert offtopic.status_code == 200
            assert offtopic.json()["answerable"] is False
            assert offtopic.json()["answer"] == NOT_FOUND

            # Delete document
            del_resp = await client.delete("/documents/guide.md")
            assert del_resp.status_code == 200
            assert del_resp.json()["existed"] is True

    asyncio.run(_exercise())
