import pytest

from src.edurag_x.learner.topic_matcher import find_best_topic_match


@pytest.fixture
def topic_profiles():
    return {
        "Database Management System": {
            "knowledge_level": "NEEDS_IMPROVEMENT",
            "accuracy": 33.33
        },
        "Operating System": {
            "knowledge_level": "PROFICIENT",
            "accuracy": 80.0
        }
    }


def test_dbms_alias_matches_canonical_topic(topic_profiles):
    result = find_best_topic_match(
        "Explain ACID properties in DBMS",
        topic_profiles
    )

    assert result["topic"] == "Database Management System"
    assert result["knowledge_level"] == "NEEDS_IMPROVEMENT"
    assert result["accuracy"] == 33.33


def test_full_topic_name_matches(topic_profiles):
    result = find_best_topic_match(
        "Explain Database Management System",
        topic_profiles
    )

    assert result["topic"] == "Database Management System"


def test_dbms_matching_is_case_insensitive(topic_profiles):
    result = find_best_topic_match(
        "Explain dbms concepts",
        topic_profiles
    )

    assert result["topic"] == "Database Management System"


def test_operating_system_topic_matches(topic_profiles):
    result = find_best_topic_match(
        "Explain Operating System scheduling",
        topic_profiles
    )

    assert result["topic"] == "Operating System"


def test_unrelated_question_returns_none(topic_profiles):
    result = find_best_topic_match(
        "Explain computer networks routing protocols",
        topic_profiles
    )

    assert result is None


def test_empty_question_returns_none(topic_profiles):
    assert find_best_topic_match("", topic_profiles) is None
    assert find_best_topic_match("   ", topic_profiles) is None


def test_invalid_topic_profiles_raises_error():
    with pytest.raises(ValueError):
        find_best_topic_match("Explain DBMS", None)


def test_missing_profile_fields_use_defaults():
    profiles = {
        "Database Management System": {}
    }

    result = find_best_topic_match("Explain DBMS", profiles)

    assert result["knowledge_level"] == "NOT_ASSESSED"
    assert result["accuracy"] == 0
