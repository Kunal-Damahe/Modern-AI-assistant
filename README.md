# AI Research Assistant: Chat with your PDFs (RAG)

Upload PDFs and ask questions in plain English. The answers come **only from your documents**, with **page-level citations** so you can verify every claim.

Built with **LangChain · FAISS · Sentence-Transformers · Gemini · Streamlit · Docker**.
[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://kunal-rag-assistant.streamlit.app)
![App screenshot](docs/screenshot_after.png)

---

## Features

- Upload one or more PDFs and chat with them
- **Hybrid search**: semantic search (`all-MiniLM-L6-v2` + FAISS) combined with BM25 keyword search using Reciprocal Rank Fusion
- **Grounded answers**: the model must answer only from retrieved context, say "not found" otherwise, and cite `[Source N]`
- **Relevance threshold**: if no chunk is relevant enough (cosine similarity < 0.30), the app answers "not found" **without calling the LLM**, which saves cost and latency
 - **Conversation memory**: follow-up questions ("give me examples of it") are rewritten into standalone questions using the last 6 messages before retrieval. The first question costs no extra LLM call
- **Page-level citations**: every answer shows the exact chunks and pages it used
- **Index caching**: uploads are fingerprinted with SHA-256, so the same PDFs are never re-embedded
- **Model fallback**: if one Gemini model fails, the next one is tried automatically
- **Dockerized**: CPU-only PyTorch, embedding model baked into the image, health check
- **Retrieval evaluation**: 25 labelled questions, Hit@4 / MRR / reject rates, run with one command (no LLM cost)
- Unit tests for chunking, retrieval, hybrid fusion, threshold and metrics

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
4. **Retrieve (hybrid):** the top 10 chunks from vector search and the top 10 from BM25 keyword search are merged with Reciprocal Rank Fusion, and the best 4 are kept. The "not found" threshold uses the best cosine similarity among all candidates.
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

## Evaluation

Retrieval is measured on 25 labelled questions about the test document: 20 answerable (each with the page that contains the answer) and 5 unanswerable. No LLM calls, so it is free and repeatable.

| Configuration | Hit@4 | MRR | False rejects | Correct rejects |
|---|---|---|---|---|
| Hashing + vector (original default) | 75% | 0.58 | 40% | 80% |
| Hashing + hybrid | 95% | 0.74 | 40% | 80% |
| Semantic + vector | 90% | 0.80 | 5% | 100% |
| **Semantic + hybrid (current default)** | **100%** | **0.86** | **5%** | **100%** |

- **Hit@4**: answerable questions where a chunk from the correct page was retrieved
- **MRR**: mean reciprocal rank of the first correct chunk (1.0 = always first)
- **False rejects**: answerable questions wrongly answered "not found" (lower is better)
- **Correct rejects**: unanswerable questions correctly answered "not found" (higher is better)

What the numbers showed:

- Switching from hashing to semantic embeddings cut false rejects from 40% to 5%.
- Adding BM25 to semantic search raised Hit@4 from 90% to 100%, helping questions with exact terms such as `aliases.json` or `LinearSVC`.
- In a first version, hybrid search raised false rejects to 10%, because keyword-ranked chunks could push the highest-similarity chunk out of the top 4. The threshold now uses the best similarity among all candidates.

Run it on your own document (edit `eval/questions.csv` first):

```bash
python eval/run_eval.py --pdf path/to/document.pdf
```

The per-question breakdown is written to [`eval/results.md`](eval/results.md).

---

## Tech stack

| Layer | Tool | Why |
|---|---|---|
| UI | Streamlit | Chat UI and file upload in pure Python |
| PDF loading | LangChain `PyPDFLoader` | One document per page, page numbers kept |
| Chunking | `RecursiveCharacterTextSplitter` | Splits at natural text boundaries |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Small, fast, free, runs on CPU |
| Vector store | FAISS | Fast local similarity search |
| Keyword search | BM25 (`rank-bm25`) | Exact terms, names and file names that embeddings can miss |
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

### Option 3: Streamlit Community Cloud (free public demo)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app**.
2. Choose this repository, branch `main`, main file `app.py`. Under **Advanced settings**, pick Python 3.11.
3. In **Secrets**, add:
   ```toml
   GOOGLE_API_KEY = "your_key"
   RAG_MAX_QUESTIONS_PER_SESSION = "15"
   ```
4. Deploy. Visitors can click **Try with a sample document** (`docs/sample_rag_guide.pdf`, a short public guide to RAG) instead of uploading their own PDF.

### Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | (required) | Your Gemini API key from Google AI Studio |
| `RAG_EMBEDDING_BACKEND` | `huggingface` | `huggingface` = semantic search. `hashing` = offline keyword-style fallback, used for fast tests |
| `RAG_RETRIEVAL_MODE` | `hybrid` | `hybrid` = semantic + BM25. `vector` = semantic only |
| `RAG_MAX_QUESTIONS_PER_SESSION` | `0` | Questions allowed per browser session (`0` = unlimited). Set it on public deployments to protect your API key |
| `RAG_MIN_RELEVANCE` | `0.30` | Minimum cosine similarity of the best chunk. Below it, the app answers "not found" without calling Gemini |

---

## Tests

```bash
python -m unittest discover tests
```

The tests cover chunking, retrieval, hybrid fusion, the relevance threshold, conversation history and the evaluation metrics. They use the offline hashing embeddings, so they run in under a second with no downloads or API key.

---

## Project structure

```text
├── app.py                 # Streamlit UI, upload handling, index caching
├── src/
│   ├── pdf_loader.py      # PDF → page documents
│   ├── text_splitter.py   # Chunking + chunk_id metadata
│   ├── embeddings.py      # Semantic and hashing embedding backends
│   ├── vector_store.py    # FAISS create / save / load
│   ├── rag_pipeline.py    # Retrieval (vector/hybrid), prompt, memory, Gemini call
│   └── evaluation.py      # Retrieval metrics (Hit@k, MRR, reject rates)
├── eval/
│   ├── questions.csv      # Labelled evaluation questions
│   ├── run_eval.py        # Runs every configuration and writes results.md
│   └── results.md         # Latest evaluation results
├── tests/                 # Unit tests
├── Dockerfile
└── docker-compose.yml
```

---

## Limitations and roadmap

Known limitations of the current version:

- **Scanned PDFs** (images only) are not supported, because there is no OCR yet.
- **Evaluation covers retrieval only:** answer quality is not yet scored automatically, and the test set is small (25 questions, one document).

Planned:

- [x] Similarity threshold: return "not found" without calling the LLM
- [x] History-aware retrieval for follow-up questions
- [x] Hybrid search (BM25 + vectors)
- [x] Retrieval evaluation with a labelled question set
- [ ] Cross-encoder re-ranker
- [ ] LLM-judged answer quality (RAGAS: faithfulness, answer relevancy)
- [ ] Upgrade to current LangChain and the `google-genai` SDK
- [ ] Public demo deployment

---

## Author

**Kunal Damahe** · [GitHub](https://github.com/Kunal-Damahe) · [LinkedIn](https://linkedin.com/in/kunaldamahe)
