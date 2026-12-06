import unittest

from langchain_core.documents import Document

from src.embeddings import HashingEmbeddings
from src.evaluation import first_hit_rank, summarize
from src.rag_pipeline import build_prompt, distance_to_similarity, format_context
from src.text_splitter import split_documents
from src.vector_store import create_vector_store
from src.rag_pipeline import (
    NOT_FOUND_MESSAGE,
    answer_question,
    best_relevance,
    build_prompt,
    distance_to_similarity,
    format_chat_history,
    format_context,
    retrieve_relevant_chunks_with_scores,
    rewrite_question,
)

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

    def test_distance_to_similarity(self):
        self.assertAlmostEqual(distance_to_similarity(0.0), 1.0)  # identical
        self.assertAlmostEqual(distance_to_similarity(2.0), 0.0)  # unrelated
        self.assertAlmostEqual(distance_to_similarity(1.085), 0.4575)


    def _small_store(self):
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
        return create_vector_store(chunks, HashingEmbeddings())

    def test_scores_of_earlier_answers_are_not_overwritten(self):
        store = self._small_store()
        first = retrieve_relevant_chunks_with_scores(store, "self-attention tokens", k=2)
        score_before = first[0].metadata["similarity_score"]

        retrieve_relevant_chunks_with_scores(store, "yellow bananas", k=2)

        self.assertEqual(first[0].metadata["similarity_score"], score_before)

    def test_low_relevance_returns_not_found_without_llm(self):
        store = self._small_store()
        answer, sources = answer_question(store, "capital of France", min_relevance=0.99)

        self.assertEqual(answer, NOT_FOUND_MESSAGE)
        self.assertEqual(sources, [])

    def test_rewrite_without_history_returns_question_unchanged(self):
        self.assertEqual(rewrite_question("what is intent", []), "what is intent")

    def test_chat_history_keeps_recent_messages_and_skips_errors(self):
        history = [{"role": "user", "content": f"question {i}"} for i in range(10)]
        history.append({"role": "assistant", "content": "Something went wrong: timeout"})

        text = format_chat_history(history)

        self.assertIn("User: question 9", text)
        self.assertNotIn("question 0", text)
        self.assertNotIn("Something went wrong", text)

    def test_hybrid_search_returns_scored_relevant_chunk(self):
        store = self._small_store()
        results = retrieve_relevant_chunks_with_scores(store, "yellow bananas", k=1, mode="hybrid")

        self.assertIn("Bananas", results[0].page_content)
        self.assertIn("similarity_score", results[0].metadata)

    def test_hybrid_threshold_uses_best_candidate(self):
        documents = [
            Document(
                page_content="keyword match",
                metadata={"similarity_score": 0.1, "pool_best_relevance": 0.6},
            )
        ]
        self.assertEqual(best_relevance(documents), 0.6)

    def test_first_hit_rank(self):
        self.assertEqual(first_hit_rank([8, 4, 10], {4}), 2)
        self.assertIsNone(first_hit_rank([8, 10], {4}))

    def test_summarize_metrics(self):
        results = [
            {"answerable": True, "rank": 1, "best_relevance": 0.5},
            {"answerable": True, "rank": None, "best_relevance": 0.2},
            {"answerable": False, "rank": None, "best_relevance": 0.1},
        ]
        metrics = summarize(results, min_relevance=0.3)

        self.assertEqual(metrics["hit_rate"], 0.5)
        self.assertEqual(metrics["mrr"], 0.5)
        self.assertEqual(metrics["false_reject_rate"], 0.5)
        self.assertEqual(metrics["correct_reject_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()