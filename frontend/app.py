"""
DocuMind Streamlit Web Frontend.

Communicates with the FastAPI REST API (default: http://localhost:8000).
Run with:
    streamlit run app.py
"""
import os
from typing import Dict, List, Optional
from urllib.parse import quote

import requests
import streamlit as st

try:
    API_URL = st.secrets["DOCUMIND_API_URL"].rstrip("/")
except Exception:
    API_URL = os.getenv("DOCUMIND_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="DocuMind RAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .badge-grounded {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: #e6f4ea;
        color: #137333;
        border: 1px solid #b7dfc5;
        margin-bottom: 0.5rem;
    }
    .badge-refused {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: #fef3c7;
        color: #92400e;
        border: 1px solid #fcd34d;
        margin-bottom: 0.5rem;
    }
    .citation-meta {
        font-size: 0.85rem;
        color: #4b5563;
        margin-bottom: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_health() -> Optional[Dict]:
    try:
        r = requests.get(f"{API_URL}/health", timeout=30)
        if r.ok:
            return r.json()
    except requests.RequestException:
        return None
    return None


def fetch_documents() -> List[Dict]:
    try:
        r = requests.get(f"{API_URL}/documents", timeout=10)
        r.raise_for_status()
        return r.json().get("documents", [])
    except requests.RequestException:
        return []


def upload_files(files) -> Dict:
    payload = [("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in files]
    r = requests.post(f"{API_URL}/upload", files=payload, timeout=180)
    if not r.ok:
        detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
        raise RuntimeError(detail)
    return r.json()


def remove_document(doc_name: str) -> Dict:
    encoded = quote(doc_name, safe="")
    r = requests.delete(f"{API_URL}/documents/{encoded}", timeout=30)
    if not r.ok:
        detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
        raise RuntimeError(detail)
    return r.json()


def ask_api(
    question: str,
    source_filter: Optional[str],
    top_k: int,
    hybrid: bool,
    rewrite: bool,
) -> Dict:
    body = {
        "question": question,
        "source_filter": source_filter,
        "top_k": top_k,
        "hybrid": hybrid,
        "rewrite": rewrite,
    }
    r = requests.post(f"{API_URL}/ask", json=body, timeout=90)
    if not r.ok:
        detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
        raise RuntimeError(detail)
    return r.json()


def render_assistant_message(msg: Dict) -> None:
    answerable = msg.get("answerable", True)
    if answerable:
        st.markdown('<span class="badge-grounded">✓ Grounded in Documents</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge-refused">⚠ Unanswerable / Refused (Insufficient Evidence)</span>', unsafe_allow_html=True)

    st.markdown(msg["content"])

    citations = msg.get("citations") or []
    if citations:
        with st.expander(f"📎 Sources & Evidence ({len(citations)})", expanded=False):
            for c in citations:
                sim = max(0.0, 1.0 - float(c.get("distance", 0.0)))
                st.markdown(
                    f"**[{c['index']}] {c['source']}** — `{c['location']}` "
                    f"*(similarity: {sim:.2f}, cosine dist: {c['distance']:.3f})*"
                )
                st.info(c["snippet"])


if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "upload_feedback" not in st.session_state:
    st.session_state.upload_feedback = []

health = api_health()
docs = fetch_documents() if health else []

with st.sidebar:
    st.title("📚 DocuMind")
    if health:
        st.success(f"API Connected · Model: `{health.get('model')}`")
    else:
        st.error(f"FastAPI backend offline at `{API_URL}`.\nStart it with: `uvicorn api:app --reload`")

    st.subheader("Upload Documents")
    uploaded = st.file_uploader(
        "Drag & drop PDF, DOCX, TXT, MD, or CSV files",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
        key=f"file_uploader_{st.session_state.uploader_key}",
    )
    if uploaded and st.button("Ingest Uploaded Files", type="primary", use_container_width=True):
        if not health:
            st.error("Cannot upload while FastAPI backend is offline.")
        else:
            with st.spinner("Extracting, chunking, and indexing documents..."):
                try:
                    res = upload_files(uploaded)
                    st.session_state.upload_feedback = res["uploaded"]
                    st.session_state.uploader_key += 1
                    st.rerun()
                except Exception as exc:
                    st.session_state.upload_feedback = []
                    st.error(f"Upload failed: {exc}")

    for item in st.session_state.upload_feedback:
        if item["status"] == "indexed":
            st.success(f"{item['filename']}: {item['chunks']} chunks indexed")
        elif item["status"] in {"warning", "skipped"}:
            st.warning(f"{item['filename']}: {item.get('detail')}")
        else:
            st.error(f"{item['filename']}: {item.get('detail')}")

    st.divider()
    col_title, col_ref = st.columns([3, 1])
    col_title.subheader(f"Active Documents ({len(docs)})")
    if col_ref.button("↻", help="Refresh document list"):
        st.rerun()

    if not docs:
        st.caption("No documents indexed yet. Upload files above to begin.")
    else:
        for d in docs:
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"**{d['source']}**  \n`{d['file_type']}` · {d['chunks']} chunks")
            if c2.button("🗑️", key=f"del_{d['source']}", help=f"Delete {d['source']}"):
                try:
                    remove_document(d["source"])
                    st.toast(f"Deleted {d['source']}")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to delete {d['source']}: {exc}")

    st.divider()
    st.subheader("Query Scope")
    doc_options = ["All Documents"] + [d["source"] for d in docs]
    selected_doc = st.selectbox("Filter by document", options=doc_options, index=0)
    source_filter = None if selected_doc == "All Documents" else selected_doc

    with st.expander("Retrieval Settings", expanded=False):
        hybrid_mode = st.toggle("Hybrid Search (Vector + BM25)", value=True)
        rewrite_mode = st.toggle("Query Rewrite (short queries)", value=False)
        top_k = st.slider("Top-K passages", min_value=2, max_value=12, value=6)

# Main chat area
head_col, clear_col = st.columns([5, 1])
head_col.title("DocuMind Document Q&A")
if clear_col.button("Clear Chat", use_container_width=True):
    st.session_state.messages = []
    st.rerun()

scope_label = f"Scoped to **{selected_doc}**" if source_filter else "Searching across **All Documents**"
st.caption(f"{scope_label} · Answers are strictly grounded in retrieved document passages.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_assistant_message(msg)

prompt = st.chat_input("Ask a question about your uploaded documents...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not health:
            err = f"FastAPI backend is not reachable at `{API_URL}`. Please start it first."
            st.error(err)
            st.session_state.messages.append(
                {"role": "assistant", "content": err, "answerable": False, "citations": []}
            )
        else:
            with st.spinner("Searching documents and generating grounded answer..."):
                try:
                    resp = ask_api(
                        question=prompt,
                        source_filter=source_filter,
                        top_k=top_k,
                        hybrid=hybrid_mode,
                        rewrite=rewrite_mode,
                    )
                    assistant_msg = {
                        "role": "assistant",
                        "content": resp["answer"],
                        "answerable": resp["answerable"],
                        "citations": resp.get("citations", []),
                    }
                    render_assistant_message(assistant_msg)
                    st.session_state.messages.append(assistant_msg)
                except Exception as exc:
                    err_msg = f"Request failed: {exc}"
                    st.error(err_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": err_msg, "answerable": False, "citations": []}
                    )
