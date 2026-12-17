import pytest

from src.edurag_x.learner.learner_profile import LearnerProfile


def test_learner_profile_initialization():
    profile = LearnerProfile("student_001")

    assert profile.learner_id == "student_001"
    assert profile.topic_performance == {}


def test_empty_learner_id_is_rejected():
    with pytest.raises(ValueError):
        LearnerProfile("")


def test_update_topic_performance():
    profile = LearnerProfile("student_001")

    result = profile.update_performance("DBMS", 8, 10)

    assert result["accuracy"] == 80.0
    assert result["knowledge_level"] == "PROFICIENT"


def test_advanced_knowledge_level():
    profile = LearnerProfile("student_001")

    result = profile.update_performance("OS", 9, 10)

    assert result["knowledge_level"] == "ADVANCED"


def test_needs_improvement_level():
    profile = LearnerProfile("student_001")

    result = profile.update_performance("CN", 3, 10)

    assert result["knowledge_level"] == "NEEDS_IMPROVEMENT"


def test_multiple_attempts_update_cumulative_accuracy():
    profile = LearnerProfile("student_001")

    profile.update_performance("DBMS", 5, 10)
    result = profile.update_performance("DBMS", 9, 10)

    assert result["attempts"] == 2
    assert result["accuracy"] == 70.0


def test_invalid_score_is_rejected():
    profile = LearnerProfile("student_001")

    with pytest.raises(ValueError):
        profile.update_performance("DBMS", 11, 10)


def test_invalid_total_questions_is_rejected():
    profile = LearnerProfile("student_001")

    with pytest.raises(ValueError):
        profile.update_performance("DBMS", 5, 0)


def test_get_full_profile():
    profile = LearnerProfile("student_001")
    profile.update_performance("DBMS", 8, 10)

    result = profile.get_full_profile()

    assert result["learner_id"] == "student_001"
    assert "Database Management System" in result["topics"]

def test_dbms_aliases_merge_into_one_topic():
    profile = LearnerProfile("student_001")

    profile.update_performance("DBMS", 5, 10)
    result = profile.update_performance(
        "Database Management System", 0, 5
    )

    assert len(profile.topic_performance) == 1
    assert "Database Management System" in profile.topic_performance
    assert result["attempts"] == 2
    assert result["total_score"] == 5
    assert result["total_questions"] == 15
    assert result["accuracy"] == pytest.approx(33.3333, rel=1e-4)
    assert result["knowledge_level"] == "NEEDS_IMPROVEMENT"


def test_topic_lookup_accepts_dbms_alias():
    profile = LearnerProfile("student_001")
    profile.update_performance("Database Management System", 8, 10)

    result = profile.get_topic_profile("dbms")

    assert result is not None
    assert result["accuracy"] == 80.0
