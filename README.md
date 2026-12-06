# AI Research Assistant: Chat with your PDFs (RAG)

Upload PDFs and ask questions in plain English. The answers come **only from your documents**, with **page-level citations** so you can verify every claim.

Built with **LangChain · FAISS · Sentence-Transformers · Gemini · Streamlit · Docker**.

![App screenshot](docs/screenshot_after.png)

---

## Features

- Upload one or more PDFs and chat with them
- **Semantic search** with `all-MiniLM-L6-v2` embeddings and a FAISS vector index
- **Grounded answers**: the model must answer only from retrieved context, say "not found" otherwise, and cite `[Source N]`
- **Relevance threshold**: if no chunk is relevant enough (cosine similarity < 0.30), the app answers "not found" **without calling the LLM**, which saves cost and latency
 - **Conversation memory**: follow-up questions ("give me examples of it") are rewritten into standalone questions using the last 6 messages before retrieval. The first question costs no extra LLM call
- **Page-level citations**: every answer shows the exact chunks and pages it used
- **Index caching**: uploads are fingerprinted with SHA-256, so the same PDFs are never re-embedded
- **Model fallback**: if one Gemini model fails, the next one is tried automatically
- **Dockerized**: CPU-only PyTorch, embedding model baked into the image, health check
- Unit tests for chunking, retrieval and prompt building

---

## How it works

```mermaid
flowchart LR
    subgraph Indexing["Indexing (once per upload)"]
        A[PDF] --> B[PyPDFLoader<br/>page-wise text]
        B --> C[Chunking<br/>1000 chars, 200 overlap]
        C --> D[Embeddings<br/>all-MiniLM-L6-v2]
        D --> E[(FAISS index<br/>saved to disk)]
    end
    subgraph Querying["Querying (every question)"]
        Q[Question] --> QE[Embed question]
        QE --> R[Top-4 similar chunks]
        E --> R
        R --> P[Grounded prompt<br/>+ source labels]
        P --> G[Gemini 2.5 Flash]
        G --> O[Answer + citations]
    end
```

1. **Load:** `PyPDFLoader` reads each page and keeps the page number in metadata.
2. **Chunk:** `RecursiveCharacterTextSplitter` splits at paragraph → line → sentence boundaries (1000 characters, 200 overlap).
3. **Embed and store:** chunks become 384-dimensional normalized vectors stored in FAISS.
4. **Retrieve:** the question is embedded with the **same model**, and the 4 nearest chunks are returned.
5. **Generate:** Gemini answers using only those chunks (temperature 0.2) and cites its sources.

---

## Results: fixing a retrieval failure

The first version used keyword-style **hashing embeddings** by default. They only match identical words, not meaning.

Test document: a 10-page project guide. Question: **"what is intent"**. The definition is on **page 4**.

| | Hashing embeddings (before) | Semantic embeddings (after) |
|---|---|---|
| Pages retrieved | 8, 10, 8, 6 (page 4 missed) | 8, **4**, 10, 7 |
| Best distance (lower = closer) | 1.417 | **1.085** |
| Answer | "Could not find the definition" | **"An intent is the user's goal"** ✅ |

Because the word "intent" appears on almost every page, keyword matching couldn't tell which chunk *defines* it. Semantic embeddings fixed this. Even in the failing case, the model answered "not found" instead of making something up, so the grounding prompt worked as intended.

| Before | After |
|---|---|
| ![Before](docs/screenshot_before.png) | ![After](docs/screenshot_after.png) |

---

## Tech stack

| Layer | Tool | Why |
|---|---|---|
| UI | Streamlit | Chat UI and file upload in pure Python |
| PDF loading | LangChain `PyPDFLoader` | One document per page, page numbers kept |
| Chunking | `RecursiveCharacterTextSplitter` | Splits at natural text boundaries |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Small, fast, free, runs on CPU |
| Vector store | FAISS | Fast local similarity search |
| LLM | Google Gemini 2.5 Flash (with fallbacks) | Fast, low cost, follows instructions well |
| Deployment | Docker, Docker Compose | Reproducible environment |

---

## Quick start

### Option 1: Docker (recommended)

```bash
git clone https://github.com/Kunal-Damahe/Modern-AI-assistant.git
cd Modern-AI-assistant
cp .env.example .env          # Windows: copy .env.example .env
# add your Gemini key to .env
docker compose up -d --build
```

Open **http://localhost:8501**. Stop it with `docker compose down`.

The FAISS indexes and uploads are stored in mounted volumes, so they survive container restarts. Your API key is **never** copied into the image (`.env` is in `.dockerignore`); it is passed at runtime.

### Option 2: Local Python

Requires Python 3.11.

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env         # macOS/Linux: cp .env.example .env
streamlit run app.py
```

### Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | (required) | Your Gemini API key from Google AI Studio |
| `RAG_EMBEDDING_BACKEND` | `huggingface` | `huggingface` = semantic search. `hashing` = offline keyword-style fallback, used for fast tests |
| `RAG_MIN_RELEVANCE` | `0.30` | Minimum cosine similarity of the best chunk. Below it, the app answers "not found" without calling Gemini |

---

## Tests

```bash
python -m unittest discover tests
```

The tests cover chunk metadata, vector retrieval and prompt construction. They use the offline hashing embeddings, so they run in under a second with no downloads or API key.

---

## Project structure

```text
├── app.py                 # Streamlit UI, upload handling, index caching
├── src/
│   ├── pdf_loader.py      # PDF → page documents
│   ├── text_splitter.py   # Chunking + chunk_id metadata
│   ├── embeddings.py      # Semantic and hashing embedding backends
│   ├── vector_store.py    # FAISS create / save / load
│   └── rag_pipeline.py    # Retrieval, prompt, Gemini call with fallback
├── tests/                 # Unit tests
├── Dockerfile
└── docker-compose.yml
```

---

## Limitations and roadmap

Known limitations of the current version:

- **Scanned PDFs** (images only) are not supported, because there is no OCR yet.
- **No automated quality evaluation yet.**

Planned:

- [x] Similarity threshold: return "not found" without calling the LLM
- [x] History-aware retrieval for follow-up questions
- [ ] Hybrid search (BM25 + vectors) and a re-ranker
- [ ] Evaluation with a test question set and RAGAS metrics
- [ ] Upgrade to current LangChain and the `google-genai` SDK
- [ ] Public demo deployment

---

## Author

**Kunal Damahe** · [GitHub](https://github.com/Kunal-Damahe) · [LinkedIn](https://linkedin.com/in/kunaldamahe)
