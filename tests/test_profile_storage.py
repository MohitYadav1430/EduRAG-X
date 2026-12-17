import json

import pytest

from src.edurag_x.learner.learner_profile import LearnerProfile
from src.edurag_x.learner.profile_storage import ProfileStorage


def test_save_and_load_profile(tmp_path):
    storage = ProfileStorage(tmp_path)
    profile = LearnerProfile("student_001")

    profile.update_performance("DBMS", 8, 10)

    storage.save_profile(profile)
    loaded = storage.load_profile("student_001")

    assert loaded.learner_id == "student_001"
    assert loaded.get_topic_profile("DBMS")["accuracy"] == 80.0


def test_load_nonexistent_profile_returns_none(tmp_path):
    storage = ProfileStorage(tmp_path)

    assert storage.load_profile("unknown_student") is None


def test_invalid_learner_id_is_rejected(tmp_path):
    storage = ProfileStorage(tmp_path)

    with pytest.raises(ValueError):
        storage.load_profile("../student")


def test_invalid_profile_object_is_rejected(tmp_path):
    storage = ProfileStorage(tmp_path)

    with pytest.raises(ValueError):
        storage.save_profile({"learner_id": "student_001"})


def test_corrupted_json_is_rejected(tmp_path):
    storage = ProfileStorage(tmp_path)

    file_path = tmp_path / "student_001.json"
    file_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError):
        storage.load_profile("student_001")


def test_profile_data_is_saved_as_valid_json(tmp_path):
    storage = ProfileStorage(tmp_path)
    profile = LearnerProfile("student_001")

    profile.update_performance("OS", 9, 10)
    storage.save_profile(profile)

    file_path = tmp_path / "student_001.json"
    data = json.loads(file_path.read_text(encoding="utf-8"))

    assert data["learner_id"] == "student_001"
    assert "OS" in data["topics"]

def test_load_profile_merges_duplicate_dbms_topics(tmp_path):
    storage = ProfileStorage(tmp_path)

    file_path = tmp_path / "student_001.json"
    old_data = {
        "learner_id": "student_001",
        "topics": {
            "DBMS": {
                "attempts": 1,
                "total_score": 5,
                "total_questions": 10,
                "accuracy": 50.0,
                "knowledge_level": "INTERMEDIATE",
                "last_updated": "2026-12-13T07:13:44.080952+00:00"
            },
            "Database Management System": {
                "attempts": 1,
                "total_score": 0,
                "total_questions": 5,
                "accuracy": 0.0,
                "knowledge_level": "NEEDS_IMPROVEMENT",
                "last_updated": "2026-12-16T06:08:28.929463+00:00"
            },
            "Operating Systems": {
                "attempts": 1,
                "total_score": 8,
                "total_questions": 10,
                "accuracy": 80.0,
                "knowledge_level": "PROFICIENT",
                "last_updated": "2026-12-15T06:00:00+00:00"
            }
        }
    }

    file_path.write_text(json.dumps(old_data), encoding="utf-8")

    loaded = storage.load_profile("student_001")

    assert "DBMS" not in loaded.topic_performance
    assert "Database Management System" in loaded.topic_performance

    dbms = loaded.get_topic_profile("DBMS")

    assert dbms["attempts"] == 2
    assert dbms["total_score"] == 5
    assert dbms["total_questions"] == 15
    assert dbms["accuracy"] == pytest.approx(33.3333, rel=1e-4)
    assert dbms["knowledge_level"] == "NEEDS_IMPROVEMENT"
    assert dbms["last_updated"] == "2026-12-16T06:08:28.929463+00:00"

    assert loaded.get_topic_profile("Operating Systems")["accuracy"] == 80.0
