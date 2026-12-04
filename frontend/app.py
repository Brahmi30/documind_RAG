
"""
DocuMind Streamlit Web Frontend.

Communicates with the FastAPI REST API.
Uses /ask/trace to get the answer and its real RAG execution trace.

Run with:
    streamlit run app.py
"""
import os
from typing import Dict, List, Optional
from urllib.parse import quote

import requests
import streamlit as st

from rag_visualizer import render_rag_lab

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


# ---------------------------------------------------------
# API FUNCTIONS
# ---------------------------------------------------------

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
    payload = [
        ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
        for f in files
    ]
    r = requests.post(f"{API_URL}/upload", files=payload, timeout=180)

    if not r.ok:
        detail = (
            r.json().get("detail", r.text)
            if r.headers.get("content-type", "").startswith("application/json")
            else r.text
        )
        raise RuntimeError(detail)

    return r.json()


def remove_document(doc_name: str) -> Dict:
    encoded = quote(doc_name, safe="")
    r = requests.delete(f"{API_URL}/documents/{encoded}", timeout=30)

    if not r.ok:
        detail = (
            r.json().get("detail", r.text)
            if r.headers.get("content-type", "").startswith("application/json")
            else r.text
        )
        raise RuntimeError(detail)

    return r.json()


def ask_trace_api(
    question: str,
    source_filter: Optional[str],
    top_k: int,
    hybrid: bool,
    rewrite: bool,
) -> Dict:
    """
    Get the normal answer and its actual execution trace
    from a single backend request.
    """
    body = {
        "question": question,
        "source_filter": source_filter,
        "top_k": top_k,
        "hybrid": hybrid,
        "rewrite": rewrite,
    }

    r = requests.post(
        f"{API_URL}/ask/trace",
        json=body,
        timeout=120,
    )

    if not r.ok:
        detail = (
            r.json().get("detail", r.text)
            if r.headers.get("content-type", "").startswith("application/json")
            else r.text
        )
        raise RuntimeError(detail)

    return r.json()


# ---------------------------------------------------------
# CHAT MESSAGE RENDERING
# ---------------------------------------------------------

def render_assistant_message(msg: Dict, message_index: int) -> None:
    answerable = msg.get("answerable", True)

    if answerable:
        st.markdown(
            '<span class="badge-grounded">✓ Grounded in Documents</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="badge-refused">⚠ Unanswerable / Refused (Insufficient Evidence)</span>',
            unsafe_allow_html=True,
        )

    st.markdown(msg.get("content", ""))

    # Display citations from the normal answer.
    citations = msg.get("citations") or []

    if citations:
        with st.expander(
            f"📎 Sources & Evidence ({len(citations)})",
            expanded=False,
        ):
            for c in citations:
                index = c.get("index", c.get("n", "?"))
                source = c.get("source", "Unknown source")
                location = c.get("location", c.get("page", "Unknown location"))
                snippet = c.get("snippet", "")

                distance = c.get("distance")

                if distance is not None:
                    distance = float(distance)
                    similarity = max(0.0, 1.0 - distance)

                    st.markdown(
                        f"**[{index}] {source}** — `{location}` "
                        f"*(similarity: {similarity:.2f}, "
                        f"cosine distance: {distance:.3f})*"
                    )
                else:
                    st.markdown(f"**[{index}] {source}** — `{location}`")

                if snippet:
                    st.info(snippet)

    # -----------------------------------------------------
    # EXPLORE RAG LAB
    # -----------------------------------------------------

    trace = msg.get("trace")

    if trace:
        active_index = st.session_state.get("active_rag_lab")

        is_open = active_index == message_index

        button_label = (
            "✕ Close RAG Lab"
            if is_open
            else "🔬 Explore RAG Lab"
        )

        if st.button(
            button_label,
            key=f"rag_lab_button_{message_index}",
            use_container_width=False,
        ):
            if is_open:
                st.session_state.active_rag_lab = None
            else:
                st.session_state.active_rag_lab = message_index

            st.rerun()

        # Show the trace belonging to this particular question.
        if st.session_state.get("active_rag_lab") == message_index:
            st.divider()
            st.subheader("🔬 RAG Lab — Internal Execution Journey")

            st.caption(
                "This visualization uses the actual execution trace "
                "generated when DocuMind answered this question."
            )

            render_rag_lab(trace, height=760)

    elif msg.get("trace_error"):
        st.warning(
            "The answer was generated, but its RAG execution trace "
            f"could not be displayed: {msg['trace_error']}"
        )


# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

if "upload_feedback" not in st.session_state:
    st.session_state.upload_feedback = []

if "active_rag_lab" not in st.session_state:
    st.session_state.active_rag_lab = None


# ---------------------------------------------------------
# BACKEND STATUS
# ---------------------------------------------------------

health = api_health()
docs = fetch_documents() if health else []


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:
    st.title("📚 DocuMind")

    if health:
        st.success(f"API Connected · Model: `{health.get('model')}`")
    else:
        st.error(
            f"FastAPI backend offline at `{API_URL}`.\n"
            "Start it with: `uvicorn api:app --reload`"
        )

    st.subheader("Upload Documents")

    uploaded = st.file_uploader(
        "Drag & drop PDF, DOCX, TXT, MD, or CSV files",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
        key=f"file_uploader_{st.session_state.uploader_key}",
    )

    if uploaded and st.button(
        "Ingest Uploaded Files",
        type="primary",
        use_container_width=True,
    ):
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
            st.success(
                f"{item['filename']}: {item['chunks']} chunks indexed"
            )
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

            c1.markdown(
                f"**{d['source']}**  \n"
                f"`{d['file_type']}` · {d['chunks']} chunks"
            )

            if c2.button(
                "🗑️",
                key=f"del_{d['source']}",
                help=f"Delete {d['source']}",
            ):
                try:
                    remove_document(d["source"])
                    st.toast(f"Deleted {d['source']}")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to delete {d['source']}: {exc}")

    st.divider()

    st.subheader("Query Scope")

    doc_options = ["All Documents"] + [
        d["source"] for d in docs
    ]

    selected_doc = st.selectbox(
        "Filter by document",
        options=doc_options,
        index=0,
    )

    source_filter = (
        None if selected_doc == "All Documents" else selected_doc
    )

    with st.expander("Retrieval Settings", expanded=False):
        hybrid_mode = st.toggle(
            "Hybrid Search (Vector + BM25)",
            value=True,
        )

        rewrite_mode = st.toggle(
            "Query Rewrite (short queries)",
            value=False,
        )

        top_k = st.slider(
            "Top-K passages",
            min_value=2,
            max_value=12,
            value=6,
        )


# ---------------------------------------------------------
# MAIN CHAT AREA
# ---------------------------------------------------------

head_col, clear_col = st.columns([5, 1])

head_col.title("DocuMind Document Q&A")

if clear_col.button("Clear Chat", use_container_width=True):
    st.session_state.messages = []
    st.session_state.active_rag_lab = None
    st.rerun()

scope_label = (
    f"Scoped to **{selected_doc}**"
    if source_filter
    else "Searching across **All Documents**"
)

st.caption(
    f"{scope_label} · "
    "Answers are strictly grounded in retrieved document passages."
)


# Display previous messages.
for message_index, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_assistant_message(msg, message_index)


# ---------------------------------------------------------
# NEW QUESTION
# ---------------------------------------------------------

prompt = st.chat_input(
    "Ask a question about your uploaded documents..."
)

if prompt:
    # Add the user's question.
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        if not health:
            err = (
                f"FastAPI backend is not reachable at `{API_URL}`. "
                "Please start it first."
            )

            st.error(err)

            st.session_state.messages.append({
                "role": "assistant",
                "content": err,
                "answerable": False,
                "citations": [],
            })

        else:
            with st.spinner(
                "Searching documents, generating answer, "
                "and capturing the RAG execution trace..."
            ):
                try:
                    # One API call returns both answer and trace.
                    response = ask_trace_api(
                        question=prompt,
                        source_filter=source_filter,
                        top_k=top_k,
                        hybrid=hybrid_mode,
                        rewrite=rewrite_mode,
                    )

                    result = response["result"]
                    trace = response["trace"]

                    assistant_msg = {
                        "role": "assistant",
                        "content": result["answer"],
                        "answerable": result["answerable"],
                        "citations": result.get("citations", []),
                        "trace": trace,
                    }

                    st.session_state.messages.append(assistant_msg)

                    message_index = len(st.session_state.messages) - 1

                    render_assistant_message(
                        assistant_msg,
                        message_index,
                    )

                except Exception as exc:
                    err_msg = f"Request failed: {exc}"

                    st.error(err_msg)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": err_msg,
                        "answerable": False,
                        "citations": [],
                    })
