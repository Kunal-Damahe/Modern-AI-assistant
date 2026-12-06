import hashlib
import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.rag_pipeline import answer_question, build_index_from_pdfs
from src.vector_store import index_exists, load_vector_store, save_vector_store
from src.embeddings import get_embedding_backend

SAMPLE_PDF = Path("docs/sample_rag_guide.pdf")


def get_question_limit():
    """Questions allowed per browser session; 0 means unlimited (local default)."""
    try:
        return max(0, int(os.getenv("RAG_MAX_QUESTIONS_PER_SESSION", "0")))
    except ValueError:
        return 0


class LocalFile:
    """Gives a file on disk the same interface as a Streamlit upload."""

    def __init__(self, path):
        self.name = path.name
        self._data = path.read_bytes()

    def getvalue(self):
        return self._data


st.set_page_config(
    page_title="AI Research Assistant",
    layout="wide",
)


def reset_document_state():
    st.session_state["vector_store"] = None
    st.session_state["chunks"] = []
    st.session_state["document_names"] = []
    st.session_state["messages"] = []
    st.session_state["index_id"] = None
    st.session_state["use_sample"] = False


def render_sources(sources):
    for index, document in enumerate(sources, start=1):
        source = Path(document.metadata.get("source", "uploaded document")).name
        page = document.metadata.get("page")
        score = document.metadata.get("similarity_score")
        page_label = f"Page {page + 1}" if isinstance(page, int) else "Unknown page"
        score_label = f" | relevance {score:.2f}" if isinstance(score, float) else ""
        with st.expander(f"Source {index}: {source} - {page_label}{score_label}"):
            st.write(document.page_content)


load_dotenv()


def uploads_fingerprint(uploaded_files):
    digest = hashlib.sha256()
    embedding_backend = get_embedding_backend()

    digest.update(f"embedding_backend:{embedding_backend}".encode("utf-8"))

    for uploaded_file in sorted(uploaded_files, key=lambda file: file.name):
        file_bytes = uploaded_file.getvalue()
        digest.update(uploaded_file.name.encode("utf-8"))
        digest.update(str(len(file_bytes)).encode("utf-8"))
        digest.update(file_bytes)

    return digest.hexdigest()[:16]


def write_uploaded_files(uploaded_files, index_id):
    upload_dir = Path("data/uploads") / index_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    pdf_paths = []

    for uploaded_file in uploaded_files:
        target_path = upload_dir / uploaded_file.name
        target_path.write_bytes(uploaded_file.getvalue())
        pdf_paths.append((target_path, uploaded_file.name))

    return pdf_paths


def write_index_manifest(index_dir, uploaded_files, chunk_count):
    manifest = {
        "document_names": [uploaded_file.name for uploaded_file in uploaded_files],
        "chunk_count": chunk_count,
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def read_index_manifest(index_dir):
    manifest_path = index_dir / "manifest.json"

    if not manifest_path.exists():
        return {"document_names": [], "chunk_count": 0}

    return json.loads(manifest_path.read_text())


for key, default_value in {
    "vector_store": None,
    "chunks": [],
    "document_names": [],
    "messages": [],
    "index_id": None,
    "use_sample": False,
    "questions_asked": 0,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default_value


st.title("AI Research Assistant")

with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if not uploaded_files and SAMPLE_PDF.exists() and not st.session_state["use_sample"]:
        if st.button("Try with a sample document", use_container_width=True):
            st.session_state["use_sample"] = True
            st.rerun()

    if not uploaded_files and st.session_state["use_sample"] and SAMPLE_PDF.exists():
        uploaded_files = [LocalFile(SAMPLE_PDF)]
        st.caption("Using the sample document. Try: *What is hybrid search?*")

    if uploaded_files:
        index_id = uploads_fingerprint(uploaded_files)
        index_dir = Path("vector_store") / index_id

        if index_id != st.session_state["index_id"]:
            with st.spinner("Reading PDFs, creating chunks, and building the vector index..."):
                if index_exists(index_dir):
                    vector_store = load_vector_store(index_dir)
                    manifest = read_index_manifest(index_dir)
                    chunks = [None] * manifest.get("chunk_count", 0)
                    document_names = manifest.get(
                        "document_names",
                        [file.name for file in uploaded_files],
                    )
                else:
                    pdf_paths = write_uploaded_files(uploaded_files, index_id)
                    vector_store, chunks = build_index_from_pdfs(pdf_paths)
                    save_vector_store(vector_store, index_dir)
                    write_index_manifest(index_dir, uploaded_files, len(chunks))
                    document_names = [file.name for file in uploaded_files]

                st.session_state["vector_store"] = vector_store
                st.session_state["chunks"] = chunks
                st.session_state["document_names"] = document_names
                st.session_state["messages"] = []
                st.session_state["index_id"] = index_id

            if st.session_state["chunks"]:
                st.success(f"Indexed {len(st.session_state['chunks'])} chunks.")
            else:
                st.success("Loaded existing FAISS index.")

    if st.session_state["document_names"]:
        st.caption("Active PDFs:")
        for document_name in st.session_state["document_names"]:
            st.caption(f"- {document_name}")
        st.caption(f"Chunks: {len(st.session_state['chunks'])}")

    if st.button("Clear documents", use_container_width=True):
        reset_document_state()
        st.rerun()


if not st.session_state["vector_store"]:
    st.info("Upload one or more PDFs, or click **Try with a sample document** in the sidebar.")
else:
    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                render_sources(message["sources"])

    question_limit = get_question_limit()
    limit_reached = question_limit and st.session_state["questions_asked"] >= question_limit

    if limit_reached:
        st.warning(
            f"This public demo allows {question_limit} questions per session. "
            "Run it locally or with Docker for unlimited use (see the README)."
        )

    question = st.chat_input(
        "Ask a question about the uploaded PDF", disabled=bool(limit_reached)
    )

    if question and not limit_reached:
        st.session_state["questions_asked"] += 1
        st.session_state["messages"].append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant chunks and asking Gemini..."):
                try:
                    answer, sources = answer_question(
                        st.session_state["vector_store"],
                        question,
                        chat_history=st.session_state["messages"][:-1],
                    )
                    st.markdown(answer)
                    render_sources(sources)
                    st.session_state["messages"].append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        }
                    )
                except Exception as error:
                    error_message = f"Something went wrong: {error}"
                    st.error(error_message)
                    st.session_state["messages"].append(
                        {"role": "assistant", "content": error_message}
                    )
