FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    RAG_EMBEDDING_BACKEND=huggingface

WORKDIR /app

# 1. CPU-only PyTorch first, so pip doesn't pull the multi-GB GPU version
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. Install the rest (copied alone first so Docker can cache this layer)
COPY requirements.txt .
RUN pip install --retries 10 --timeout 60 -r requirements.txt

# 3. Download the embedding model at build time, so containers start fast and work offline
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# 4. Copy the app code last (code changes don't re-trigger the slow steps above)
COPY . .

EXPOSE 8501

# 5. Docker checks every 30s that Streamlit is alive
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]