import pytest

from src.edurag_x.learner.adaptive_teaching_engine import (
    AdaptiveTeachingEngine
)


def test_generates_personalized_learning_plan():
    engine = AdaptiveTeachingEngine()

    profile = {
        "learner_id": "student_001",
        "topics": {
            "DBMS": {"accuracy": 30},
            "OS": {"accuracy": 55},
            "CN": {"accuracy": 90}
        }
    }

    result = engine.generate_learning_plan(profile)

    assert result["status"] == "LEARNING_GAPS_FOUND"
    assert result["total_topics_to_improve"] == 2
    assert result["learning_path"][0]["topic"] == "DBMS"


def test_all_topics_mastered():
    engine = AdaptiveTeachingEngine()

    profile = {
        "learner_id": "student_001",
        "topics": {
            "DBMS": {"accuracy": 90},
            "OS": {"accuracy": 85}
        }
    }

    result = engine.generate_learning_plan(profile)

    assert result["status"] == "ALL_TOPICS_MASTERED"
    assert result["learning_path"] == []


def test_invalid_profile_is_rejected():
    engine = AdaptiveTeachingEngine()

    with pytest.raises(ValueError):
        engine.generate_learning_plan("invalid")


def test_learning_plan_contains_learner_id():
    engine = AdaptiveTeachingEngine()

    profile = {
        "learner_id": "student_001",
        "topics": {"DBMS": {"accuracy": 40}}
    }

    result = engine.generate_learning_plan(profile)

    assert result["learner_id"] == "student_001"