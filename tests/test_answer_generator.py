from unittest.mock import Mock, patch
import pytest

from src.edurag_x.rag.answer_generator import GroundedAnswerGenerator


@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_generate_answer_returns_response(mock_client_class):
    mock_client = Mock()
    mock_client_class.return_value = mock_client

    mock_response = Mock()
    mock_response.text = "DBMS manages databases. [Source: dbms.pdf, Page: 1]"
    mock_client.models.generate_content.return_value = mock_response

    generator = GroundedAnswerGenerator()

    chunks = [
        {
            "source": "dbms.pdf",
            "page_number": 1,
            "text": "A DBMS is software used to manage databases."
        }
    ]

    result = generator.generate_answer("What is DBMS?", chunks)

    assert "DBMS manages databases" in result
    mock_client.models.generate_content.assert_called_once()


@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_prompt_contains_document_context(mock_client_class):
    mock_client = Mock()
    mock_client_class.return_value = mock_client

    mock_response = Mock()
    mock_response.text = "Test answer"
    mock_client.models.generate_content.return_value = mock_response

    generator = GroundedAnswerGenerator()

    chunks = [
        {
            "source": "dbms.pdf",
            "page_number": 2,
            "text": "Normalization reduces data redundancy."
        }
    ]

    generator.generate_answer("What is normalization?", chunks)

    call_arguments = mock_client.models.generate_content.call_args.kwargs
    prompt = call_arguments["contents"]

    assert "dbms.pdf" in prompt
    assert "PAGE: 2" in prompt
    assert "Normalization reduces data redundancy." in prompt


@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_empty_question_is_rejected(mock_client_class):
    generator = GroundedAnswerGenerator()

    with pytest.raises(ValueError):
        generator.generate_answer("", [])


@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_empty_retrieved_chunks_return_abstention(mock_client_class):
    generator = GroundedAnswerGenerator()

    result = generator.generate_answer("What is DBMS?", [])

    assert "could not find relevant information" in result


@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_api_error_raises_runtime_error(mock_client_class):
    mock_client = Mock()
    mock_client_class.return_value = mock_client

    mock_client.models.generate_content.side_effect = Exception("API unavailable")

    generator = GroundedAnswerGenerator()

    chunks = [
        {
            "source": "dbms.pdf",
            "page_number": 1,
            "text": "DBMS manages databases."
        }
    ]

    with pytest.raises(
        RuntimeError,
        match="Answer generation failed: API unavailable"
    ):
        generator.generate_answer("What is DBMS?", chunks)

@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_generate_questions_validates_and_returns_evidence(mock_client_class):
    import json

    mock_client = Mock()
    mock_client_class.return_value = mock_client

    mock_response = Mock()
    mock_response.text = json.dumps({
        "questions": [{
            "question": "What does a DBMS manage?",
            "options": [
                "Databases",
                "Operating systems",
                "Networks",
                "Compilers"
            ],
            "correct_answer": "Databases",
            "explanation": "The source states that DBMS manages databases.",
            "evidence_quote": "A DBMS is software used to manage databases."
        }]
    })
    mock_client.models.generate_content.return_value = mock_response

    generator = GroundedAnswerGenerator()

    chunks = [{
        "source": "dbms.pdf",
        "page_number": 2,
        "text": "A DBMS is software used to manage databases."
    }]

    result = generator.generate_questions(
        "DBMS",
        chunks,
        num_questions=1,
        difficulty="EASY"
    )

    assert len(result) == 1
    assert result[0]["correct_answer"] == "Databases"
    assert result[0]["source"] == "dbms.pdf"
    assert result[0]["page_number"] == 2
    assert result[0]["difficulty"] == "EASY"


@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_generate_questions_rejects_unsupported_evidence(mock_client_class):
    import json

    mock_client = Mock()
    mock_client_class.return_value = mock_client

    mock_response = Mock()
    mock_response.text = json.dumps({
        "questions": [{
            "question": "What does a DBMS manage?",
            "options": ["Databases", "OS", "Networks", "Compilers"],
            "correct_answer": "Databases",
            "explanation": "DBMS manages databases.",
            "evidence_quote": "This sentence does not exist in the PDF."
        }]
    })
    mock_client.models.generate_content.return_value = mock_response

    generator = GroundedAnswerGenerator()

    chunks = [{
        "source": "dbms.pdf",
        "page_number": 1,
        "text": "A DBMS is software used to manage databases."
    }]

    with pytest.raises(ValueError, match="No questions passed"):
        generator.generate_questions("DBMS", chunks, num_questions=1)


@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_generate_questions_rejects_invalid_options(mock_client_class):
    import json

    mock_client = Mock()
    mock_client_class.return_value = mock_client

    mock_response = Mock()
    mock_response.text = json.dumps({
        "questions": [{
            "question": "What does a DBMS manage?",
            "options": ["Databases", "Databases", "Networks", "Compilers"],
            "correct_answer": "Databases",
            "explanation": "The source supports this answer.",
            "evidence_quote": "A DBMS is software used to manage databases."
        }]
    })
    mock_client.models.generate_content.return_value = mock_response

    generator = GroundedAnswerGenerator()

    chunks = [{
        "source": "dbms.pdf",
        "page_number": 1,
        "text": "A DBMS is software used to manage databases."
    }]

    with pytest.raises(ValueError, match="No questions passed"):
        generator.generate_questions("DBMS", chunks, num_questions=1)


@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_generate_questions_api_failure_raises_runtime_error(mock_client_class):
    mock_client = Mock()
    mock_client_class.return_value = mock_client
    mock_client.models.generate_content.side_effect = Exception("API unavailable")

    generator = GroundedAnswerGenerator()

    chunks = [{
        "source": "dbms.pdf",
        "page_number": 1,
        "text": "A DBMS is software used to manage databases."
    }]

    with pytest.raises(
        RuntimeError,
        match="Question generation failed: API unavailable"
    ):
        generator.generate_questions("DBMS", chunks, num_questions=1)


@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_generate_questions_rejects_invalid_question_count(mock_client_class):
    generator = GroundedAnswerGenerator()

    chunks = [{
        "source": "dbms.pdf",
        "page_number": 1,
        "text": "A DBMS is software used to manage databases."
    }]

    with pytest.raises(ValueError):
        generator.generate_questions("DBMS", chunks, num_questions=0)


@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_generate_questions_returns_only_valid_questions_when_one_is_invalid(
    mock_client_class
):
    import json

    mock_client = Mock()
    mock_client_class.return_value = mock_client

    valid_question = {
        "question": "What does COMMIT do?",
        "options": ["Saves changes", "Rolls back", "Deletes data", "Creates a table"],
        "correct_answer": "Saves changes",
        "explanation": "The evidence supports saving changes.",
        "evidence_quote": "COMMIT permanently saves transaction changes."
    }

    invalid_question = {
        "question": "What does an unsupported operation do?",
        "options": ["Option A", "Option A", "Option C", "Option D"],
        "correct_answer": "Option A",
        "explanation": "Unsupported evidence.",
        "evidence_quote": "This quote is not present in the document."
    }

    mock_response = Mock()
    mock_response.text = json.dumps({
        "questions": [
            valid_question,
            valid_question,
            valid_question,
            valid_question,
            invalid_question
        ]
    })
    mock_client.models.generate_content.return_value = mock_response

    generator = GroundedAnswerGenerator()

    chunks = [{
        "source": "dbms.pdf",
        "page_number": 1,
        "text": "COMMIT permanently saves transaction changes."
    }]

    result = generator.generate_questions(
        "Database Management System",
        chunks,
        num_questions=5,
        difficulty="MEDIUM"
    )

    assert len(result) == 1

@patch("src.edurag_x.rag.answer_generator.genai.Client")
def test_generate_questions_retries_to_fill_missing_questions(mock_client_class):
    import json

    mock_client = Mock()
    mock_client_class.return_value = mock_client

    questions = []
    for index in range(5):
        questions.append({
            "question": f"What is transaction concept {index + 1}?",
            "options": [
                f"Correct answer {index + 1}",
                "Wrong option B",
                "Wrong option C",
                "Wrong option D"
            ],
            "correct_answer": f"Correct answer {index + 1}",
            "explanation": "Supported by the supplied evidence.",
            "evidence_quote": "COMMIT permanently saves transaction changes."
        })

    first_response = Mock()
    first_response.text = json.dumps({"questions": questions[:4]})

    second_response = Mock()
    second_response.text = json.dumps({"questions": [questions[4]]})

    mock_client.models.generate_content.side_effect = [
        first_response,
        second_response
    ]

    generator = GroundedAnswerGenerator()

    chunks = [{
        "source": "dbms.pdf",
        "page_number": 1,
        "text": "COMMIT permanently saves transaction changes."
    }]

    result = generator.generate_questions(
        "Database Management System",
        chunks,
        num_questions=5,
        difficulty="MEDIUM"
    )

    assert len(result) == 5
    assert len({item["question"] for item in result}) == 5
    assert mock_client.models.generate_content.call_count == 2
