from src.edurag_x.rag.answer_generator import GroundedAnswerGenerator
from src.edurag_x.rag.citation_validator import CitationValidator
from src.edurag_x.rag.evidence_verifier import EvidenceVerifier


class RAGPipeline:
    """Coordinates retrieval, evidence filtering and answer generation."""

    def __init__(
        self,
        retriever,
        answer_generator=None,
        citation_validator=None,
        evidence_verifier=None,
        evidence_relevance_filter=None
    ):
        if retriever is None:
            raise ValueError("retriever cannot be None.")

        self.retriever = retriever

        self.answer_generator = (
            answer_generator
            if answer_generator is not None
            else GroundedAnswerGenerator()
        )

        self.citation_validator = (
            citation_validator
            if citation_validator is not None
            else CitationValidator()
        )

        self.evidence_verifier = (
            evidence_verifier
            if evidence_verifier is not None
            else EvidenceVerifier()
        )

        self.evidence_relevance_filter = evidence_relevance_filter

    def answer_question(
        self,
        question,
        top_k=5,
        min_similarity=None,
        learner_context=None
    ):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        retrieval_options = {"top_k": top_k}

        if min_similarity is not None:
            retrieval_options["min_similarity"] = min_similarity

        query_embedding = None

        if self.evidence_relevance_filter is not None:
            query_embedding = self.retriever.embed_query(question)
            retrieval_options["query_embedding"] = query_embedding

        retrieved_chunks = self.retriever.retrieve(
            question,
            **retrieval_options
        )

        evidence_chunks = retrieved_chunks

        if self.evidence_relevance_filter is not None:
            evidence_chunks = self.evidence_relevance_filter.filter(
                query_embedding,
                retrieved_chunks
            )

            if not evidence_chunks:
                return {
                    "question": question,
                    "status": "INSUFFICIENT_EVIDENCE",
                    "answer": (
                        "I could not find sufficiently relevant "
                        "evidence in the uploaded documents "
                        "to answer this question."
                    ),
                    "error": None,
                    "retrieved_chunks": retrieved_chunks,
                    "filtered_chunks": [],
                    "citation_validation": None,
                    "evidence_verification": None
                }

        try:
            if learner_context is None:
                answer = self.answer_generator.generate_answer(
                    question,
                    evidence_chunks
                )
            else:
                answer = self.answer_generator.generate_answer(
                    question,
                    evidence_chunks,
                    learner_context=learner_context
                )

        except RuntimeError as error:
            result = {
                "question": question,
                "status": "ANSWER_GENERATION_FAILED",
                "answer": None,
                "error": str(error),
                "retrieved_chunks": retrieved_chunks,
                "citation_validation": None,
                "evidence_verification": None
            }

            if self.evidence_relevance_filter is not None:
                result["filtered_chunks"] = evidence_chunks

            return result

        citation_validation = self.citation_validator.validate(
            answer,
            evidence_chunks
        )

        evidence_verification = self.evidence_verifier.verify(
            answer,
            evidence_chunks
        )

        result = {
            "question": question,
            "status": "COMPLETED",
            "answer": answer,
            "error": None,
            "retrieved_chunks": retrieved_chunks,
            "citation_validation": citation_validation,
            "evidence_verification": evidence_verification
        }

        if self.evidence_relevance_filter is not None:
            result["filtered_chunks"] = evidence_chunks

        return result

    def generate_assessment_questions(
        self,
        topic,
        num_questions=5,
        difficulty="MEDIUM",
        top_k=5,
        min_similarity=None
    ):
        """Generate PDF-grounded MCQs for a given academic topic."""

        if not isinstance(topic, str) or not topic.strip():
            raise ValueError("Topic cannot be empty.")

        if (
            isinstance(num_questions, bool)
            or not isinstance(num_questions, int)
            or not 1 <= num_questions <= 10
        ):
            raise ValueError(
                "num_questions must be an integer between 1 and 10."
            )

        if not isinstance(difficulty, str):
            raise ValueError("Invalid difficulty level.")

        difficulty = difficulty.upper()

        if difficulty not in {"EASY", "MEDIUM", "HARD"}:
            raise ValueError(
                "difficulty must be EASY, MEDIUM, or HARD."
            )

        retrieval_options = {"top_k": top_k}

        if min_similarity is not None:
            retrieval_options["min_similarity"] = min_similarity

        query_embedding = None

        if self.evidence_relevance_filter is not None:
            query_embedding = self.retriever.embed_query(topic)
            retrieval_options["query_embedding"] = query_embedding

        retrieved_chunks = self.retriever.retrieve(
            topic,
            **retrieval_options
        )

        evidence_chunks = retrieved_chunks

        if self.evidence_relevance_filter is not None:
            evidence_chunks = self.evidence_relevance_filter.filter(
                query_embedding,
                retrieved_chunks
            )

        if not evidence_chunks:
            return {
                "topic": topic,
                "status": "INSUFFICIENT_EVIDENCE",
                "questions": [],
                "error": None,
                "retrieved_chunks": retrieved_chunks,
                "filtered_chunks": []
            }

        try:
            questions = self.answer_generator.generate_questions(
                topic,
                evidence_chunks,
                num_questions=num_questions,
                difficulty=difficulty
            )

        except RuntimeError as error:
            return {
                "topic": topic,
                "status": "QUESTION_GENERATION_FAILED",
                "questions": [],
                "error": str(error),
                "retrieved_chunks": retrieved_chunks,
                "filtered_chunks": evidence_chunks
            }

        except ValueError as error:
            return {
                "topic": topic,
                "status": "QUESTION_VALIDATION_FAILED",
                "questions": [],
                "error": str(error),
                "retrieved_chunks": retrieved_chunks,
                "filtered_chunks": evidence_chunks
            }

        return {
            "topic": topic,
            "status": "COMPLETED",
            "questions": questions,
            "error": None,
            "retrieved_chunks": retrieved_chunks,
            "filtered_chunks": evidence_chunks
        }
