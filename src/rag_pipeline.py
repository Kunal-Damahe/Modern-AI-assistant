import os
import json
import re
from pathlib import Path
from langchain_core.documents import Document
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

from .pdf_loader import load_pdf
from .text_splitter import split_documents
from .vector_store import create_vector_store


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
FALLBACK_GEMINI_MODELS = [
    DEFAULT_GEMINI_MODEL,
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-flash-latest",
    "gemini-pro",
]

DEFAULT_MIN_RELEVANCE = 0.30
NOT_FOUND_MESSAGE = (
    "I could not find relevant information about this in the uploaded document."
)


MAX_HISTORY_MESSAGES = 6

DEFAULT_RETRIEVAL_MODE = "hybrid"
CANDIDATE_POOL = 10  # candidates taken from each retriever before fusion
RRF_K = 60  # standard constant for Reciprocal Rank Fusion


def get_retrieval_mode():
    return os.getenv("RAG_RETRIEVAL_MODE", DEFAULT_RETRIEVAL_MODE).lower()


def get_min_relevance():
    return float(os.getenv("RAG_MIN_RELEVANCE", DEFAULT_MIN_RELEVANCE))

UPLOAD_DIR = Path("data/uploads")
INDEX_ROOT = Path("vector_store")


def _safe_filename(filename):
    return "".join(
        character if character.isalnum() or character in ("-", "_", ".") else "_"
        for character in filename
    )


def _load_pdf_with_display_name(pdf_path, display_name=None):
    documents = load_pdf(str(pdf_path))
    source_name = display_name or Path(pdf_path).name

    for document in documents:
        document.metadata["source"] = source_name

    return documents


def build_index_from_pdf(pdf_path, display_name=None):
    documents = _load_pdf_with_display_name(pdf_path, display_name)
    chunks = split_documents(documents)
    vector_store = create_vector_store(chunks)
    return vector_store, chunks


def build_index_from_pdfs(pdf_paths):
    documents = []

    for pdf_path, display_name in pdf_paths:
        documents.extend(_load_pdf_with_display_name(pdf_path, display_name))

    chunks = split_documents(documents)
    vector_store = create_vector_store(chunks)
    return vector_store, chunks


def retrieve_relevant_chunks(vector_store, question, k=4):
    return vector_store.similarity_search(question, k=k)


def distance_to_similarity(distance):
    """FAISS returns squared L2 distance. For normalized vectors,
    distance = 2 - 2 * cosine, so cosine = 1 - distance / 2."""
    return 1 - distance / 2


def _tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _chunk_key(document):
    return document.metadata.get("chunk_id", document.page_content)


def _bm25_index(vector_store):
    """Build the BM25 keyword index once per vector store and reuse it."""
    cached = getattr(vector_store, "_bm25_cache", None)
    if cached is None:
        from rank_bm25 import BM25Okapi

        # FAISS keeps every chunk in its docstore; BM25 needs the full list.
        chunks = list(vector_store.docstore._dict.values())
        bm25 = BM25Okapi([_tokenize(chunk.page_content) for chunk in chunks])
        cached = (bm25, chunks)
        vector_store._bm25_cache = cached
    return cached


def _vector_search(vector_store, question, k):
    results = vector_store.similarity_search_with_score(question, k=k)
    return [(document, distance_to_similarity(float(distance))) for document, distance in results]


def _hybrid_search(vector_store, question, k, pool=CANDIDATE_POOL):
    """Combine vector search and BM25 keyword search with Reciprocal Rank Fusion."""
    vector_results = _vector_search(vector_store, question, pool)

    bm25, chunks = _bm25_index(vector_store)
    scores = bm25.get_scores(_tokenize(question))
    keyword_ranking = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    keyword_results = [chunks[i] for i in keyword_ranking[:pool] if scores[i] > 0]

    fused_scores = {}
    documents = {}
    similarities = {}

    for rank, (document, similarity) in enumerate(vector_results):
        key = _chunk_key(document)
        documents[key] = document
        similarities[key] = similarity
        fused_scores[key] = fused_scores.get(key, 0.0) + 1 / (RRF_K + rank + 1)

    for rank, document in enumerate(keyword_results):
        key = _chunk_key(document)
        documents.setdefault(key, document)
        fused_scores[key] = fused_scores.get(key, 0.0) + 1 / (RRF_K + rank + 1)

    top_keys = sorted(fused_scores, key=fused_scores.get, reverse=True)[:k]

    # Chunks found only by BM25 still need a cosine similarity for the threshold.
    missing = [key for key in top_keys if key not in similarities]
    if missing:
        query_vector = vector_store._embed_query(question)
        chunk_vectors = vector_store._embed_documents(
            [documents[key].page_content for key in missing]
        )
        for key, chunk_vector in zip(missing, chunk_vectors):
            similarities[key] = sum(a * b for a, b in zip(query_vector, chunk_vector))

    # Best cosine among all candidates: used by the "not found" threshold, so
    # re-ranking by keywords never hides that a relevant chunk exists.
    pool_best = max(similarities.values(), default=0.0)
    return [(documents[key], similarities[key]) for key in top_keys], pool_best


def best_relevance(documents):
    """Relevance used for the "not found" decision."""
    return max(
        (
            document.metadata.get("pool_best_relevance", document.metadata["similarity_score"])
            for document in documents
        ),
        default=0.0,
    )


def retrieve_relevant_chunks_with_scores(vector_store, question, k=4, mode=None):
    mode = mode or get_retrieval_mode()

    pool_best = None
    if mode == "hybrid":
        results, pool_best = _hybrid_search(vector_store, question, k)
    else:
        results = _vector_search(vector_store, question, k)

    documents = []
    for document, similarity in results:
        # Copy the chunk: never modify the objects stored inside FAISS,
        # otherwise later questions overwrite the scores of earlier answers.
        metadata = dict(document.metadata)
        metadata["similarity_score"] = float(similarity)
        if pool_best is not None:
            metadata["pool_best_relevance"] = float(pool_best)
        documents.append(Document(page_content=document.page_content, metadata=metadata))

    return documents


def format_context(documents):
    context_blocks = []

    for index, document in enumerate(documents, start=1):
        source = Path(document.metadata.get("source", "uploaded document")).name
        page = document.metadata.get("page")
        page_text = f"page {page + 1}" if isinstance(page, int) else "unknown page"
        context_blocks.append(
            f"[Source {index}: {source}, {page_text}]\n{document.page_content}"
        )

    return "\n\n".join(context_blocks)


def build_prompt(question, retrieved_documents):
    context = format_context(retrieved_documents)

    return f"""
You are an AI research assistant. Answer the user's question using only the context below.

Rules:
- If the context does not contain the answer, say you could not find it in the uploaded document.
- Be accurate, concise, and clear.
- Include short source references like [Source 1] when making claims from the document.

Context:
{context}

Question:
{question}

Answer:
""".strip()


def get_gemini_api_key():
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is missing. Add it to your .env file.")

    return api_key


def call_gemini(prompt, model_name, api_key):
    model_path = model_name
    if model_path.startswith("models/"):
        model_path = model_path.removeprefix("models/")

    api_versions = ["v1beta", "v1"]
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": prompt,
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 1024,
        },
    }

    last_error = None

    for api_version in api_versions:
        url = (
            f"https://generativelanguage.googleapis.com/{api_version}/models/"
            f"{model_path}:generateContent?key={api_key}"
        )
        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(
                f"{model_name} on {api_version} failed: {error.code} {detail}"
            )
            if error.code != 404:
                raise last_error from error
        except URLError as error:
            raise RuntimeError(f"Could not reach Gemini API: {error.reason}") from error

    raise last_error or RuntimeError(f"Gemini model {model_name} failed.")


def generate_text(prompt, model_name=DEFAULT_GEMINI_MODEL):
    api_key = get_gemini_api_key()
    candidate_models = [model_name] + [
        fallback for fallback in FALLBACK_GEMINI_MODELS if fallback != model_name
    ]
    errors = []

    for candidate_model in candidate_models:
        try:
            data = call_gemini(prompt, candidate_model, api_key)
            break
        except RuntimeError as error:
            errors.append(str(error))
    else:
        raise RuntimeError("Gemini API request failed:\n" + "\n".join(errors))

    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini returned no answer candidates.")

    parts = candidates[0].get("content", {}).get("parts", [])
    answer_parts = [part.get("text", "") for part in parts if part.get("text")]
    answer = "\n".join(answer_parts).strip()

    if not answer:
        raise RuntimeError("Gemini returned an empty answer.")

    return answer


def generate_answer(question, retrieved_documents, model_name=DEFAULT_GEMINI_MODEL):
    prompt = build_prompt(question, retrieved_documents)
    return generate_text(prompt, model_name=model_name)


def format_chat_history(chat_history, max_messages=MAX_HISTORY_MESSAGES):
    lines = []

    for message in (chat_history or [])[-max_messages:]:
        content = str(message.get("content", "")).strip()
        if not content or content.startswith("Something went wrong"):
            continue
        role = "User" if message.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {content[:500]}")

    return "\n".join(lines)


def build_rewrite_prompt(question, history_text):
    return f"""
Rewrite the user's latest question so it can be understood without the conversation.
Replace words like "it", "this", "that" or "more" with the topic they refer to.
If the question is already clear on its own, return it unchanged.
Return only the rewritten question, nothing else.

Conversation:
{history_text}

Latest question: {question}

Standalone question:
""".strip()


def rewrite_question(question, chat_history, model_name=DEFAULT_GEMINI_MODEL):
    history_text = format_chat_history(chat_history)

    # First question: nothing to rewrite, so no extra LLM call.
    if not history_text:
        return question

    try:
        rewritten = generate_text(build_rewrite_prompt(question, history_text), model_name)
    except RuntimeError:
        return question

    return rewritten.strip().strip('"') or question


def answer_question(
    vector_store,
    question,
    k=4,
    model_name=DEFAULT_GEMINI_MODEL,
    min_relevance=None,
    chat_history=None,
):
    if min_relevance is None:
        min_relevance = get_min_relevance()

    # Turn follow-ups like "explain it more" into a standalone question.
    search_question = rewrite_question(question, chat_history, model_name=model_name)

    retrieved_documents = retrieve_relevant_chunks_with_scores(
        vector_store, search_question, k=k
    )
    # Nothing relevant enough: answer directly, without calling Gemini.
    if best_relevance(retrieved_documents) < min_relevance:
        return NOT_FOUND_MESSAGE, []

    answer = generate_answer(search_question, retrieved_documents, model_name=model_name)
    return answer, retrieved_documents

