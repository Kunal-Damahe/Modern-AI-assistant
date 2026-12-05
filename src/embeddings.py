import hashlib
import math
import os
import re

from langchain_core.embeddings import Embeddings
from langchain_community.embeddings import HuggingFaceEmbeddings


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_HASH_DIMENSIONS = 384
DEFAULT_EMBEDDING_BACKEND = "huggingface"

def get_embedding_backend():
        return os.getenv("RAG_EMBEDDING_BACKEND", DEFAULT_EMBEDDING_BACKEND).lower()


class HashingEmbeddings(Embeddings):
    """Offline deterministic embeddings for local development without downloads."""

    def __init__(self, dimensions=DEFAULT_HASH_DIMENSIONS):
        self.dimensions = dimensions

    def embed_documents(self, texts):
        return [self._embed(text) for text in texts]

    def embed_query(self, text):
        return self._embed(text)

    def _embed(self, text):
        tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
        features = tokens + [
            f"{tokens[index]}_{tokens[index + 1]}"
            for index in range(len(tokens) - 1)
        ]
        vector = [0.0] * self.dimensions

        for feature in features:
            digest = hashlib.md5(feature.encode("utf-8")).hexdigest()
            bucket = int(digest[:8], 16) % self.dimensions
            vector[bucket] += 1.0

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector

        return [value / norm for value in vector]

    


def get_embedding_model(model_name=DEFAULT_EMBEDDING_MODEL):
    backend = get_embedding_backend()

    if backend == "hashing":
        return HashingEmbeddings()

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
