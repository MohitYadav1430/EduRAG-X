import pytest

from src.edurag_x.learner.learning_path_recommender import (
    LearningPathRecommender
)


def test_recommends_learning_path():
    recommender = LearningPathRecommender()

    gaps = [
        {"topic": "OS", "accuracy": 55},
        {"topic": "DBMS", "accuracy": 30},
        {"topic": "CN", "accuracy": 65}
    ]

    result = recommender.recommend(gaps)

    assert len(result) == 3
    assert result[0]["topic"] == "DBMS"
    assert result[1]["topic"] == "OS"
    assert result[2]["topic"] == "CN"


def test_learning_sequence_is_assigned():
    recommender = LearningPathRecommender()

    result = recommender.recommend([
        {"topic": "DBMS", "accuracy": 30},
        {"topic": "OS", "accuracy": 55}
    ])

    assert result[0]["sequence"] == 1
    assert result[1]["sequence"] == 2


def test_empty_gaps_return_empty_list():
    recommender = LearningPathRecommender()

    assert recommender.recommend([]) == []


def test_invalid_input_is_rejected():
    recommender = LearningPathRecommender()

    with pytest.raises(ValueError):
        recommender.recommend("invalid")


def test_invalid_accuracy_is_rejected():
    recommender = LearningPathRecommender()

    with pytest.raises(ValueError):
        recommender.recommend([
            {"topic": "DBMS", "accuracy": 120}
        ])


def test_foundational_action():
    recommender = LearningPathRecommender()

    result = recommender.recommend([
        {"topic": "OS", "accuracy": 35}
    ])

    assert result[0]["recommended_action"] == "RETEACH_FROM_BASICS"