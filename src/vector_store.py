from pathlib import Path

from langchain_community.vectorstores import FAISS

try:
    from .embeddings import get_embedding_model
except ImportError:
    from embeddings import get_embedding_model


DEFAULT_INDEX_DIR = Path("vector_store/faiss_index")


def create_vector_store(chunks, embedding_model=None):
    if not chunks:
        raise ValueError("Cannot create a vector store without document chunks.")

    embeddings = embedding_model or get_embedding_model()
    return FAISS.from_documents(chunks, embeddings)


def save_vector_store(vector_store, index_dir=DEFAULT_INDEX_DIR):
    index_path = Path(index_dir)
    index_path.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(index_path))
    return index_path


def index_exists(index_dir=DEFAULT_INDEX_DIR):
    index_path = Path(index_dir)
    return (index_path / "index.faiss").exists() and (index_path / "index.pkl").exists()


def load_vector_store(index_dir=DEFAULT_INDEX_DIR, embedding_model=None):
    embeddings = embedding_model or get_embedding_model()

    try:
        return FAISS.load_local(
            str(index_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    except TypeError:
        return FAISS.load_local(str(index_dir), embeddings)


def build_vector_store_from_documents(documents, index_dir=DEFAULT_INDEX_DIR):
    try:
        from .text_splitter import split_documents
    except ImportError:
        from text_splitter import split_documents

    chunks = split_documents(documents)
    vector_store = create_vector_store(chunks)
    save_vector_store(vector_store, index_dir)
    return vector_store, chunks
