import math


class EvidenceRelevanceFilter:
    """Filters retrieved documents using query-document relevance."""

    def __init__(self, vector_store, min_relevance=0.60):

        if vector_store is None:
            raise ValueError("vector_store cannot be None.")

        self._validate_threshold(min_relevance)

        self.vector_store = vector_store
        self.min_relevance = float(min_relevance)

    @staticmethod
    def _validate_threshold(value):

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not -1.0 <= value <= 1.0
        ):
            raise ValueError(
                "min_relevance must be a finite number between -1 and 1."
            )

    def filter(self, query_embedding, retrieved_chunks):

        if not isinstance(retrieved_chunks, list):
            raise ValueError(
                "retrieved_chunks must be a list."
            )

        if not retrieved_chunks:
            return []

        for chunk in retrieved_chunks:

            if not isinstance(chunk, dict):
                raise ValueError(
                    "Every retrieved chunk must be a dictionary."
                )

        # Pass copies so the original retrieved documents
        # are not modified by downstream scoring operations.
        documents = [
            dict(chunk)
            for chunk in retrieved_chunks
        ]

        scored_chunks = self.vector_store.score_documents(
            query_embedding=query_embedding,
            documents=documents
        )

        if not isinstance(scored_chunks, list):
            raise ValueError(
                "score_documents must return a list."
            )

        relevant_chunks = []

        for chunk in scored_chunks:

            if not isinstance(chunk, dict):
                continue

            score = chunk.get("similarity_score")

            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
            ):
                continue

            if not math.isfinite(score):
                continue

            if score >= self.min_relevance:
                relevant_chunks.append(chunk)

        return relevant_chunks