from unittest.mock import Mock

import pytest

from src.edurag_x.rag.rag_pipeline import RAGPipeline


def test_complete_rag_workflow():

    question = "What is database normalization?"

    retrieved_chunks = [
        {
            "source": "dbms_sample.pdf",
            "page_number": 1,
            "text": "Normalization reduces data redundancy."
        }
    ]

    retriever = Mock()
    retriever.retrieve.return_value = retrieved_chunks

    answer_generator = Mock()
    answer_generator.generate_answer.return_value = (
        "Normalization reduces data redundancy. "
        "[Source: dbms_sample.pdf, Page: 1]"
    )

    citation_validator = Mock()
    citation_validator.validate.return_value = {
        "total_citations": 1,
        "valid_citations": 1,
        "invalid_citations": 0,
        "missing_citations": False,
        "all_valid": True
    }

    evidence_verifier = Mock()
    evidence_verifier.verify.return_value = {
        "verification_status": "COMPLETED",
        "claims": [
            {
                "claim": "Normalization reduces data redundancy.",
                "status": "SUPPORTED"
            }
        ]
    }

    pipeline = RAGPipeline(
        retriever=retriever,
        answer_generator=answer_generator,
        citation_validator=citation_validator,
        evidence_verifier=evidence_verifier
    )

    result = pipeline.answer_question(question)

    assert result["question"] == question
    assert result["status"] == "COMPLETED"
    assert result["answer"] is not None
    assert result["error"] is None
    assert result["retrieved_chunks"] == retrieved_chunks
    assert result["citation_validation"]["all_valid"] is True
    assert result["evidence_verification"]["verification_status"] == "COMPLETED"

    retriever.retrieve.assert_called_once_with(question, top_k=5)
    answer_generator.generate_answer.assert_called_once_with(
        question, retrieved_chunks
    )
    citation_validator.validate.assert_called_once_with(
        result["answer"], retrieved_chunks
    )
    evidence_verifier.verify.assert_called_once_with(
        result["answer"], retrieved_chunks
    )


def test_rag_pipeline_rejects_empty_question():

    retriever = Mock()

    pipeline = RAGPipeline(
        retriever=retriever,
        answer_generator=Mock(),
        citation_validator=Mock(),
        evidence_verifier=Mock()
    )

    with pytest.raises(ValueError, match="Question cannot be empty."):
        pipeline.answer_question("")

    retriever.retrieve.assert_not_called()


def test_answer_generation_failure_stops_validation():

    question = "What is database normalization?"

    retrieved_chunks = [
        {
            "source": "dbms_sample.pdf",
            "page_number": 1,
            "text": "Normalization reduces data redundancy."
        }
    ]

    retriever = Mock()
    retriever.retrieve.return_value = retrieved_chunks

    answer_generator = Mock()
    answer_generator.generate_answer.side_effect = RuntimeError(
        "Answer generation failed: API unavailable"
    )

    citation_validator = Mock()
    evidence_verifier = Mock()

    pipeline = RAGPipeline(
        retriever=retriever,
        answer_generator=answer_generator,
        citation_validator=citation_validator,
        evidence_verifier=evidence_verifier
    )

    result = pipeline.answer_question(question)

    assert result["question"] == question
    assert result["status"] == "ANSWER_GENERATION_FAILED"
    assert result["answer"] is None
    assert "API unavailable" in result["error"]
    assert result["retrieved_chunks"] == retrieved_chunks
    assert result["citation_validation"] is None
    assert result["evidence_verification"] is None

    citation_validator.validate.assert_not_called()
    evidence_verifier.verify.assert_not_called()


def test_rag_pipeline_forwards_learner_context():

    question = "What is DBMS?"

    retrieved_chunks = [
        {
            "source": "dbms.pdf",
            "page_number": 1,
            "text": "A DBMS manages databases."
        }
    ]

    learner_context = {
        "topic": "DBMS",
        "knowledge_level": "ADVANCED",
        "accuracy": 90
    }

    retriever = Mock()
    retriever.retrieve.return_value = retrieved_chunks

    answer_generator = Mock()
    answer_generator.generate_answer.return_value = (
        "A DBMS manages databases. "
        "[Source: dbms.pdf, Page: 1]"
    )

    citation_validator = Mock()
    citation_validator.validate.return_value = {
        "total_citations": 1,
        "valid_citations": 1,
        "invalid_citations": 0,
        "missing_citations": False,
        "all_valid": True
    }

    evidence_verifier = Mock()
    evidence_verifier.verify.return_value = {
        "verification_status": "COMPLETED",
        "claims": [
            {
                "claim": "A DBMS manages databases.",
                "status": "SUPPORTED"
            }
        ]
    }

    pipeline = RAGPipeline(
        retriever=retriever,
        answer_generator=answer_generator,
        citation_validator=citation_validator,
        evidence_verifier=evidence_verifier
    )

    result = pipeline.answer_question(
        question,
        learner_context=learner_context
    )

    assert result["status"] == "COMPLETED"

    answer_generator.generate_answer.assert_called_once_with(
        question,
        retrieved_chunks,
        learner_context=learner_context
    )

    citation_validator.validate.assert_called_once_with(
        result["answer"], retrieved_chunks
    )

    evidence_verifier.verify.assert_called_once_with(
        result["answer"], retrieved_chunks
    )
from unittest.mock import Mock


def test_assessment_question_generation_success():

    topic = "Database Normalization"
    chunks = [
        {
            "source": "dbms_sample.pdf",
            "page_number": 1,
            "text": "Normalization reduces data redundancy."
        }
    ]
    questions = [
        {
            "question": "What is the purpose of normalization?",
            "options": ["Reduce redundancy", "Increase duplication",
                        "Delete tables", "Remove databases"],
            "correct_answer": "Reduce redundancy",
            "explanation": "Normalization reduces redundant data.",
            "difficulty": "MEDIUM",
            "evidence_quote": "Normalization reduces data redundancy.",
            "source": "dbms_sample.pdf",
            "page_number": 1
        }
    ]

    retriever = Mock()
    retriever.embed_query.return_value = [0.1, 0.2]
    retriever.retrieve.return_value = chunks

    evidence_filter = Mock()
    evidence_filter.filter.return_value = chunks

    answer_generator = Mock()
    answer_generator.generate_questions.return_value = questions

    pipeline = RAGPipeline(
        retriever=retriever,
        answer_generator=answer_generator,
        evidence_relevance_filter=evidence_filter
    )

    result = pipeline.generate_assessment_questions(
        topic,
        num_questions=1,
        difficulty="MEDIUM"
    )

    assert result["status"] == "COMPLETED"
    assert result["questions"] == questions
    assert result["error"] is None
    assert result["filtered_chunks"] == chunks

    retriever.embed_query.assert_called_once_with(topic)
    evidence_filter.filter.assert_called_once_with([0.1, 0.2], chunks)
    answer_generator.generate_questions.assert_called_once_with(
        topic,
        chunks,
        num_questions=1,
        difficulty="MEDIUM"
    )


def test_assessment_generation_stops_without_relevant_evidence():

    retriever = Mock()
    retriever.embed_query.return_value = [0.1, 0.2]
    retriever.retrieve.return_value = [
        {"source": "notes.pdf", "page_number": 1, "text": "Unrelated content."}
    ]

    evidence_filter = Mock()
    evidence_filter.filter.return_value = []

    answer_generator = Mock()

    pipeline = RAGPipeline(
        retriever=retriever,
        answer_generator=answer_generator,
        evidence_relevance_filter=evidence_filter
    )

    result = pipeline.generate_assessment_questions("DBMS")

    assert result["status"] == "INSUFFICIENT_EVIDENCE"
    assert result["questions"] == []
    assert result["error"] is None
    answer_generator.generate_questions.assert_not_called()


def test_assessment_generation_handles_api_failure():

    chunks = [
        {"source": "dbms.pdf", "page_number": 1, "text": "DBMS manages data."}
    ]

    retriever = Mock()
    retriever.retrieve.return_value = chunks

    answer_generator = Mock()
    answer_generator.generate_questions.side_effect = RuntimeError(
        "Gemini API unavailable"
    )

    pipeline = RAGPipeline(
        retriever=retriever,
        answer_generator=answer_generator
    )

    result = pipeline.generate_assessment_questions("DBMS")

    assert result["status"] == "QUESTION_GENERATION_FAILED"
    assert result["questions"] == []
    assert "Gemini API unavailable" in result["error"]


def test_assessment_generation_rejects_empty_topic():

    retriever = Mock()

    pipeline = RAGPipeline(
        retriever=retriever,
        answer_generator=Mock()
    )

    with pytest.raises(ValueError, match="Topic cannot be empty."):
        pipeline.generate_assessment_questions(" ")

    retriever.retrieve.assert_not_called()


def test_assessment_generation_rejects_invalid_difficulty():

    retriever = Mock()

    pipeline = RAGPipeline(
        retriever=retriever,
        answer_generator=Mock()
    )

    with pytest.raises(ValueError, match="difficulty must be EASY, MEDIUM, or HARD."):
        pipeline.generate_assessment_questions(
            "DBMS",
            difficulty="EXTREME"
        )

    retriever.retrieve.assert_not_called()
