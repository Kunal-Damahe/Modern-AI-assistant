import unittest

from langchain_core.documents import Document

from src.embeddings import HashingEmbeddings
from src.rag_pipeline import build_prompt, format_context
from src.text_splitter import split_documents
from src.vector_store import create_vector_store


class PipelineTests(unittest.TestCase):
    def test_split_documents_adds_chunk_ids(self):
        documents = [
            Document(
                page_content="Artificial intelligence helps people search documents. " * 50,
                metadata={"source": "sample.pdf", "page": 0},
            )
        ]

        chunks = split_documents(documents, chunk_size=300, chunk_overlap=50)

        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].metadata["chunk_id"], 0)
        self.assertEqual(chunks[0].metadata["source"], "sample.pdf")

    def test_vector_store_retrieves_relevant_chunk(self):
        chunks = [
            Document(
                page_content="Transformers use self-attention to connect tokens.",
                metadata={"source": "paper.pdf", "page": 0},
            ),
            Document(
                page_content="Bananas are yellow fruit.",
                metadata={"source": "fruit.pdf", "page": 0},
            ),
        ]

        vector_store = create_vector_store(chunks, HashingEmbeddings())
        results = vector_store.similarity_search("What is self-attention?", k=1)

        self.assertIn("self-attention", results[0].page_content)

    def test_prompt_contains_context_and_question(self):
        documents = [
            Document(
                page_content="Self-attention compares each token with other tokens.",
                metadata={"source": "paper.pdf", "page": 0},
            )
        ]

        prompt = build_prompt("What is self-attention?", documents)
        context = format_context(documents)

        self.assertIn("What is self-attention?", prompt)
        self.assertIn("Self-attention compares", context)
        self.assertIn("Source 1", prompt)


if __name__ == "__main__":
    unittest.main()
