import math

from src.edurag_x.llm.embedding_engine import EmbeddingEngine


class Retriever:
    """Semantic retriever backed by a vector store."""

    def __init__(self, vector_store, embedding_engine=None):

        if vector_store is None:
            raise ValueError("vector_store cannot be None.")

        self.vector_store = vector_store
        self.embedding_engine = (
            embedding_engine
            if embedding_engine is not None
            else EmbeddingEngine()
        )

    @staticmethod
    def _validate_query(query):

        if not isinstance(query, str):
            raise ValueError("Search query must be a string.")

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

    @staticmethod
    def _validate_top_k(top_k):

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError("top_k must be greater than zero.")

    @staticmethod
    def _validate_min_similarity(min_similarity):

        if min_similarity is None:
            return

        if (
            isinstance(min_similarity, bool)
            or not isinstance(min_similarity, (int, float))
        ):
            raise ValueError("min_similarity must be a number.")

        if not math.isfinite(min_similarity):
            raise ValueError("min_similarity must be finite.")

        if not -1.0 <= min_similarity <= 1.0:
            raise ValueError(
                "min_similarity must be between -1 and 1."
            )

    def embed_query(self, query):

        self._validate_query(query)

        return self.embedding_engine.embed_query(query)

    def retrieve(
        self,
        query,
        top_k=5,
        min_similarity=None,
        query_embedding=None
    ):

        self._validate_query(query)
        self._validate_top_k(top_k)
        self._validate_min_similarity(min_similarity)

        if query_embedding is None:
            query_embedding = self.embed_query(query)

        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k
        )

        if not isinstance(results, list):
            raise ValueError(
                "Vector store search must return a list."
            )

        if min_similarity is None:
            return results

        filtered_results = []

        for result in results:

            if not isinstance(result, dict):
                continue

            score = result.get("similarity_score")

            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
            ):
                continue

            if not math.isfinite(score):
                continue

            if score >= min_similarity:
                filtered_results.append(result)

        return filtered_results