import pytest

from src.edurag_x.learner.learning_gap_detector import LearningGapDetector


@pytest.fixture
def learner_profile():
    return {
        "learner_id": "student_001",
        "topics": {
            "DBMS": {
                "accuracy": 35.0,
                "knowledge_level": "NEEDS_IMPROVEMENT"
            },
            "OS": {
                "accuracy": 55.0,
                "knowledge_level": "INTERMEDIATE"
            },
            "CN": {
                "accuracy": 85.0,
                "knowledge_level": "ADVANCED"
            }
        }
    }


def test_detects_learning_gaps(learner_profile):
    detector = LearningGapDetector(minimum_accuracy=70)

    gaps = detector.detect_gaps(learner_profile)

    assert len(gaps) == 2
    assert gaps[0]["topic"] == "DBMS"
    assert gaps[1]["topic"] == "OS"


def test_gaps_are_sorted_by_accuracy(learner_profile):
    detector = LearningGapDetector()

    gaps = detector.detect_gaps(learner_profile)

    assert gaps[0]["accuracy"] <= gaps[1]["accuracy"]


def test_no_gaps_when_all_topics_are_strong():
    detector = LearningGapDetector()

    profile = {
        "topics": {
            "DBMS": {"accuracy": 90}
        }
    }

    assert detector.detect_gaps(profile) == []


def test_recommendation_for_weak_topic():
    assert (
        LearningGapDetector._recommend_action(30)
        == "RETEACH_FROM_BASICS"
    )


def test_recommendation_for_intermediate_topic():
    assert (
        LearningGapDetector._recommend_action(55)
        == "PROVIDE_FOUNDATIONAL_EXPLANATION"
    )


def test_recommendation_for_targeted_practice():
    assert (
        LearningGapDetector._recommend_action(65)
        == "PROVIDE_TARGETED_PRACTICE"
    )


def test_invalid_threshold_is_rejected():
    with pytest.raises(ValueError):
        LearningGapDetector(minimum_accuracy=120)


def test_invalid_profile_is_rejected():
    detector = LearningGapDetector()

    with pytest.raises(ValueError):
        detector.detect_gaps("invalid")