# AI Research Assistant

A production-style Retrieval-Augmented Generation (RAG) app for chatting with PDF documents.

## Features

- Upload one or more PDFs
- Extract and chunk document text
- Build a FAISS vector index
- Ask natural-language questions
- Retrieve relevant source chunks
- Generate grounded answers with Gemini
- Show page-level citations and retrieved source text
- Persist FAISS indexes for repeated uploads

## Architecture

```text
User uploads PDFs
        |
        v
PyPDFLoader extracts text
        |
        v
RecursiveCharacterTextSplitter creates chunks
        |
        v
Embeddings convert chunks into vectors
        |
        v
FAISS stores and searches vectors
        |
        v
Gemini receives question + retrieved context
        |
        v
Streamlit shows answer and citations
```

## Tech Stack

| Layer | Tool |
| --- | --- |
| UI | Streamlit |
| PDF loading | LangChain PyPDFLoader |
| Chunking | LangChain RecursiveCharacterTextSplitter |
| Embeddings | Sentence Transformers or offline hashing fallback |
| Vector DB | FAISS |
| LLM | Google Gemini |
| Backend | Python |

## Setup

Create your environment file:

```powershell
copy .env.example .env
```

Add your Gemini key to `.env`:

```text
GOOGLE_API_KEY=your_key_here
```

Install dependencies:

```powershell
venv\Scripts\pip.exe install -r requirements.txt
```

Run the app:

```powershell
venv\Scripts\streamlit.exe run app.py
```

Open:

```text
http://localhost:8501
```

## Embedding Modes

The default mode is:

```text
RAG_EMBEDDING_BACKEND=hashing
```

This works offline and is useful for demos. For stronger semantic retrieval, use:

```text
RAG_EMBEDDING_BACKEND=huggingface
```

That mode downloads `sentence-transformers/all-MiniLM-L6-v2` the first time it runs.

## Run Tests

```powershell
venv\Scripts\python.exe -m unittest discover tests
```

## Run With Docker

Build the image:

```powershell
docker build -t ai-research-assistant .
```

Run the container:

```powershell
docker run --env-file .env -p 8501:8501 ai-research-assistant
```

Or use Docker Compose:

```powershell
docker compose up --build
```

Open:

```text
http://localhost:8501
```

## Publish To GitHub

Initialize Git:

```powershell
git init
git add .
git commit -m "Initial AI Research Assistant project"
```

Create an empty GitHub repository, then connect it:

```powershell
git remote add origin https://github.com/YOUR_USERNAME/rag-assistant.git
git branch -M main
git push -u origin main
```

Do not commit `.env`. Use `.env.example` to show required environment variables.

## Project Structure

```text
app.py                  Streamlit application
src/pdf_loader.py       PDF loading
src/text_splitter.py    Chunking
src/embeddings.py       Embedding backends
src/vector_store.py     FAISS helpers
src/rag_pipeline.py     Retrieval and Gemini answer generation
tests/                  Basic pipeline tests
```

## Notes

- Keep `.env` private. Do not commit API keys.
- FAISS indexes are saved under `vector_store/`.
- Uploaded PDFs are stored under `data/uploads/`.
