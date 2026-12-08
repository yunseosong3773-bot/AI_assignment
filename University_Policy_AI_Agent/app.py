from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from policy_rag import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBED_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_PERSIST_DIR,
    DEFAULT_TOP_K,
    ask_ollama_policy_agent,
    build_vector_store,
    extract_pdf_pages,
    load_vector_store,
    retrieve_relevant_chunks,
    split_into_chunks,
)


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="University Policy AI Agent",
    page_icon="🎓",
    layout="wide",
)


# ============================================================
# 2. SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "index_info" not in st.session_state:
    st.session_state.index_info = None


# ============================================================
# 3. HEADER
# ============================================================

st.title("🎓 University Policy AI Agent")
st.write(
    """
    Ask questions about university academic policies using **RAG, ChromaDB, and Ollama**.
    The assistant retrieves relevant passages from the uploaded policy PDF, cites supporting
    page numbers, and avoids inventing policies not found in the document.
    """
)


# ============================================================
# 4. SIDEBAR SETTINGS
# ============================================================

with st.sidebar:
    st.header("⚙️ Settings")

    st.subheader("Chunking & Retrieval")
    chunk_unit = st.selectbox(
        "Chunk length unit",
        options=["words", "chars"],
        index=0,
    )
    default_size = DEFAULT_CHUNK_SIZE if chunk_unit == "words" else 600
    default_overlap = DEFAULT_CHUNK_OVERLAP if chunk_unit == "words" else 100

    chunk_size = st.number_input(
        "Chunk size",
        min_value=20,
        max_value=2000,
        value=default_size,
        step=10,
    )
    chunk_overlap = st.number_input(
        "Chunk overlap",
        min_value=0,
        max_value=500,
        value=default_overlap,
        step=5,
    )
    top_k = st.slider(
        "Retrieval depth (top_k)",
        min_value=1,
        max_value=10,
        value=DEFAULT_TOP_K,
    )

    st.divider()
    st.subheader("Ollama & ChromaDB")
    embed_model = st.text_input("Ollama Embedding Model", value=DEFAULT_EMBED_MODEL)
    llm_model = st.text_input("Ollama LLM Model", value=DEFAULT_LLM_MODEL)
    persist_dir = st.text_input("ChromaDB Directory", value=DEFAULT_PERSIST_DIR)

    show_chunks = st.checkbox("Display retrieved text chunks", value=True)

    st.divider()
    clear_chat_btn = st.button("🗑️ Clear Conversation", use_container_width=True)


if clear_chat_btn:
    st.session_state.messages = []
    st.rerun()

# Load existing persistent DB on startup if available
if st.session_state.vector_store is None:
    loaded_store = load_vector_store(
        embed_model=embed_model,
        persist_directory=persist_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
    )
    if loaded_store is not None:
        st.session_state.vector_store = loaded_store


# ============================================================
# 5. UPLOAD & BUILD / REBUILD VECTOR DATABASE
# ============================================================

st.header("1. Upload Policy PDF & Build Vector Database")

uploaded_pdf = st.file_uploader(
    "Upload a university policy PDF (e.g., luc_shb.pdf)",
    type=["pdf"],
)

build_btn = st.button(
    "📚 Process PDF & Build / Rebuild ChromaDB",
    type="primary",
    use_container_width=True,
)

if build_btn:
    if uploaded_pdf is None:
        st.error("Please upload a PDF policy document first.")
    elif int(chunk_overlap) >= int(chunk_size):
        st.error("Chunk overlap must be smaller than chunk size.")
    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_pdf.getvalue())
            tmp_path = Path(tmp.name)

        try:
            with st.spinner("Extracting PDF text, splitting into chunks, and indexing into ChromaDB..."):
                pages = extract_pdf_pages(tmp_path, source_name=uploaded_pdf.name)
                if not pages:
                    st.error("No readable text was found in the uploaded PDF.")
                else:
                    chunks = split_into_chunks(
                        pages=pages,
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(chunk_overlap),
                        unit=chunk_unit,
                    )
                    store, build_time = build_vector_store(
                        chunks=chunks,
                        embed_model=embed_model,
                        persist_directory=persist_dir,
                        collection_name=DEFAULT_COLLECTION_NAME,
                        rebuild=True,
                    )
                    st.session_state.vector_store = store
                    st.session_state.index_info = {
                        "file_name": uploaded_pdf.name,
                        "pages": len(pages),
                        "chunks": len(chunks),
                        "build_time": round(build_time, 2),
                    }
                    st.success(
                        f"Indexed '{uploaded_pdf.name}' ({len(pages)} pages → {len(chunks)} chunks) "
                        f"in {build_time:.2f}s."
                    )
        except Exception as exc:
            st.error(f"Failed to process PDF: {exc}")
        finally:
            if tmp_path.exists():
                tmp_path.unlink()


if st.session_state.index_info:
    info = st.session_state.index_info
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Policy File", info["file_name"])
    with col2:
        st.metric("Extracted Pages", info["pages"])
    with col3:
        st.metric("Stored Chunks", info["chunks"])
    with col4:
        st.metric("Index Time (s)", info["build_time"])


# ============================================================
# 6. QUESTION ANSWERING INTERFACE
# ============================================================

st.header("2. Ask Policy Questions")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("pages"):
                st.caption("PDF Page References: " + ", ".join(f"Page {p}" for p in msg["pages"]))
            if show_chunks and msg.get("chunks"):
                with st.expander("🧩 Retrieved Text Chunks"):
                    for i, c in enumerate(msg["chunks"], start=1):
                        st.markdown(
                            f"**Chunk {i}** — File: `{c['source']}` | Page: `{c['page']}` | ID: `{c['chunk_id']}`"
                        )
                        st.text(c["text"])


question = st.chat_input("Type your question about university policy...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if st.session_state.vector_store is None:
            msg_text = "Please upload a policy PDF and click **Process PDF & Build / Rebuild ChromaDB** first."
            st.warning(msg_text)
            st.session_state.messages.append({"role": "assistant", "content": msg_text})
        else:
            try:
                with st.spinner("Searching ChromaDB and generating grounded answer with Ollama..."):
                    retrieved_docs, _ = retrieve_relevant_chunks(
                        vector_store=st.session_state.vector_store,
                        question=question,
                        top_k=int(top_k),
                    )
                    result = ask_ollama_policy_agent(
                        question=question,
                        docs=retrieved_docs,
                        llm_model=llm_model,
                    )

                answer_text = result["answer"]
                ref_pages = result["pages"]
                chunk_items = [
                    {
                        "source": d.metadata.get("source", "policy.pdf"),
                        "page": d.metadata.get("page", "N/A"),
                        "chunk_id": d.metadata.get("chunk_id", ""),
                        "text": d.page_content,
                    }
                    for d in retrieved_docs
                ]

                st.markdown(answer_text)
                if ref_pages:
                    st.caption("PDF Page References: " + ", ".join(f"Page {p}" for p in ref_pages))
                if show_chunks and chunk_items:
                    with st.expander("🧩 Retrieved Text Chunks"):
                        for i, c in enumerate(chunk_items, start=1):
                            st.markdown(
                                f"**Chunk {i}** — File: `{c['source']}` | Page: `{c['page']}` | ID: `{c['chunk_id']}`"
                            )
                            st.text(c["text"])

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "pages": ref_pages,
                        "chunks": chunk_items,
                    }
                )
            except Exception as exc:
                st.error(f"Error generating answer: {exc}")