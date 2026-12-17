import pytest

from src.edurag_x.learner.assessment_engine import AssessmentEngine
from src.edurag_x.learner.learner_profile import LearnerProfile


def test_evaluates_correct_answers():
    engine = AssessmentEngine()

    questions = [
        {"question": "What is DBMS?", "correct_answer": "Database"},
        {"question": "What is OS?", "correct_answer": "Operating System"}
    ]

    answers = ["Database", "Operating System"]

    result = engine.evaluate_answers(questions, answers)

    assert result["score"] == 2
    assert result["accuracy"] == 100.0


def test_evaluates_incorrect_answers():
    engine = AssessmentEngine()

    questions = [{"question": "What is DBMS?", "correct_answer": "Database"}]

    result = engine.evaluate_answers(questions, ["Wrong"])

    assert result["score"] == 0
    assert result["accuracy"] == 0.0


def test_case_insensitive_answer_matching():
    engine = AssessmentEngine()

    questions = [{"correct_answer": "Database"}]

    result = engine.evaluate_answers(questions, ["database"])

    assert result["score"] == 1


def test_empty_questions_are_rejected():
    engine = AssessmentEngine()

    with pytest.raises(ValueError):
        engine.evaluate_answers([], [])


def test_mismatched_answer_count_is_rejected():
    engine = AssessmentEngine()

    with pytest.raises(ValueError):
        engine.evaluate_answers(
            [{"correct_answer": "A"}],
            []
        )


def test_evaluation_updates_learner_profile():
    engine = AssessmentEngine()
    profile = LearnerProfile("student_001")

    questions = [
        {"correct_answer": "A"},
        {"correct_answer": "B"}
    ]

    result = engine.evaluate_and_update(
        profile,
        "DBMS",
        questions,
        ["A", "B"]
    )

    assert result["score"] == 2
    assert result["topic_profile"]["accuracy"] == 100.0