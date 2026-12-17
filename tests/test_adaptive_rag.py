from unittest.mock import Mock, patch

from src.edurag_x.rag.answer_generator import GroundedAnswerGenerator


@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_adaptive_context_changes_teaching_prompt(mock_client_class):
    mock_client = Mock()
    mock_client_class.return_value = mock_client

    mock_response = Mock()
    mock_response.text = "DBMS is software that manages databases."
    mock_client.models.generate_content.return_value = mock_response

    generator = GroundedAnswerGenerator()

    chunks = [{
        "source": "dbms.pdf",
        "page_number": 1,
        "text": "A DBMS is software used to manage databases."
    }]

    generator.generate_answer(
        "What is DBMS?",
        chunks,
        learner_context={
            "topic": "DBMS",
            "knowledge_level": "NEEDS_IMPROVEMENT"
        }
    )

    prompt = mock_client.models.generate_content.call_args.kwargs["contents"]

    assert "NEEDS_IMPROVEMENT" in prompt
    assert "very simple language" in prompt
    assert "dbms.pdf" in prompt


@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_advanced_learner_receives_advanced_guidance(mock_client_class):
    mock_client = Mock()
    mock_client_class.return_value = mock_client

    mock_response = Mock()
    mock_response.text = "Advanced DBMS explanation."
    mock_client.models.generate_content.return_value = mock_response

    generator = GroundedAnswerGenerator()

    chunks = [{
        "source": "dbms.pdf",
        "page_number": 2,
        "text": "Database indexing improves query performance."
    }]

    generator.generate_answer(
        "Explain indexing.",
        chunks,
        learner_context={
            "topic": "DBMS",
            "knowledge_level": "ADVANCED"
        }
    )

    prompt = mock_client.models.generate_content.call_args.kwargs["contents"]

    assert "ADVANCED" in prompt
    assert "advanced implications" in prompt
    assert "dbms.pdf" in prompt


@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_invalid_learner_context_is_rejected(mock_client_class):
    generator = GroundedAnswerGenerator()

    chunks = [{
        "source": "dbms.pdf",
        "page_number": 1,
        "text": "DBMS manages databases."
    }]

    try:
        generator.generate_answer(
            "What is DBMS?",
            chunks,
            learner_context="invalid"
        )
        assert False, "Expected ValueError"
    except ValueError as error:
        assert "learner_context must be a dictionary" in str(error)


@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_intermediate_learner_receives_intermediate_guidance(mock_client_class):
    mock_client = Mock()
    mock_client_class.return_value = mock_client

    mock_response = Mock()
    mock_response.text = "DBMS explanation with practical examples."
    mock_client.models.generate_content.return_value = mock_response

    generator = GroundedAnswerGenerator()

    chunks = [{
        "source": "dbms.pdf",
        "page_number": 1,
        "text": "A DBMS manages data and supports database operations."
    }]

    generator.generate_answer(
        "What is DBMS?",
        chunks,
        learner_context={
            "topic": "DBMS",
            "knowledge_level": "INTERMEDIATE"
        }
    )

    prompt = mock_client.models.generate_content.call_args.kwargs["contents"]

    assert "INTERMEDIATE" in prompt
    assert "core concepts" in prompt
    assert "practical examples" in prompt
    assert "dbms.pdf" in prompt
