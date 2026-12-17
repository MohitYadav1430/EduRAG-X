import json
import re
from pathlib import Path

from src.edurag_x.learner.learner_profile import LearnerProfile


class ProfileStorage:
    """Saves and loads learner profiles using JSON."""

    def __init__(self, storage_dir="data/learner_profiles"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def _get_file_path(self, learner_id):
        if (
            not isinstance(learner_id, str)
            or not re.fullmatch(r"[a-zA-Z0-9_-]+", learner_id)
        ):
            raise ValueError("Invalid learner_id.")

        return self.storage_dir / f"{learner_id}.json"

    def save_profile(self, profile):
        if not isinstance(profile, LearnerProfile):
            raise ValueError("Expected a LearnerProfile instance.")

        file_path = self._get_file_path(profile.learner_id)
        data = profile.get_full_profile()
        temp_path = file_path.with_suffix(".tmp")

        try:
            with temp_path.open("w", encoding="utf-8") as file:
                json.dump(data, file, indent=4)

            temp_path.replace(file_path)

        finally:
            if temp_path.exists():
                temp_path.unlink()

        return str(file_path)

    @staticmethod
    def _merge_topic_profiles(existing, incoming):
        """Merge two topic records without losing assessment history."""
        for record in (existing, incoming):
            if not isinstance(record, dict):
                raise ValueError("Invalid topic profile data.")

            for field in ("attempts", "total_score", "total_questions"):
                value = record.get(field)

                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                ):
                    raise ValueError(
                        f"Invalid {field} in topic profile."
                    )

        attempts = existing["attempts"] + incoming["attempts"]
        total_score = (
            existing["total_score"] + incoming["total_score"]
        )
        total_questions = (
            existing["total_questions"] + incoming["total_questions"]
        )

        if total_questions <= 0 or total_score > total_questions:
            raise ValueError("Invalid assessment totals in topic profile.")

        accuracy = (total_score / total_questions) * 100

        timestamps = [
            record.get("last_updated")
            for record in (existing, incoming)
            if isinstance(record.get("last_updated"), str)
        ]

        latest_timestamp = max(timestamps) if timestamps else None

        return {
            "attempts": attempts,
            "total_score": total_score,
            "total_questions": total_questions,
            "accuracy": accuracy,
            "knowledge_level": LearnerProfile._classify_knowledge(
                accuracy
            ),
            "last_updated": latest_timestamp
        }

    def load_profile(self, learner_id):
        file_path = self._get_file_path(learner_id)

        if not file_path.exists():
            return None

        try:
            with file_path.open("r", encoding="utf-8") as file:
                data = json.load(file)

            if (
                not isinstance(data, dict)
                or data.get("learner_id") != learner_id
                or not isinstance(data.get("topics"), dict)
            ):
                raise ValueError("Invalid learner profile data.")

            profile = LearnerProfile(learner_id)

            for topic, topic_data in data["topics"].items():
                canonical_topic = LearnerProfile._normalize_topic(topic)

                if canonical_topic in profile.topic_performance:
                    profile.topic_performance[canonical_topic] = (
                        self._merge_topic_profiles(
                            profile.topic_performance[canonical_topic],
                            topic_data
                        )
                    )
                else:
                    profile.topic_performance[canonical_topic] = topic_data

            return profile

        except (json.JSONDecodeError, OSError) as error:
            raise ValueError(
                f"Could not load learner profile: {error}"
            ) from error
