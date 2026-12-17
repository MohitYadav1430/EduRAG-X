from datetime import datetime, timezone


class LearnerProfile:
    """Maintains a learner's topic-wise knowledge profile."""

    def __init__(self, learner_id):
        if not isinstance(learner_id, str) or not learner_id.strip():
            raise ValueError("learner_id cannot be empty.")

        self.learner_id = learner_id.strip()
        self.topic_performance = {}

    @staticmethod
    def _normalize_topic(topic):
        """Normalize known aliases to a canonical topic name."""
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError("Topic cannot be empty.")

        cleaned_topic = topic.strip()
        normalized = " ".join(cleaned_topic.casefold().split())

        aliases = {
            "dbms": "Database Management System",
            "database management system": "Database Management System",
        }

        return aliases.get(normalized, cleaned_topic)

    def update_performance(self, topic, score, total_questions):
        topic = self._normalize_topic(topic)

        if (
            isinstance(score, bool)
            or not isinstance(score, int)
            or score < 0
        ):
            raise ValueError("Score must be a non-negative integer.")

        if (
            isinstance(total_questions, bool)
            or not isinstance(total_questions, int)
            or total_questions <= 0
        ):
            raise ValueError("total_questions must be positive.")

        if score > total_questions:
            raise ValueError("Score cannot exceed total_questions.")

        if topic not in self.topic_performance:
            self.topic_performance[topic] = {
                "attempts": 0,
                "total_score": 0,
                "total_questions": 0,
                "accuracy": 0.0,
                "knowledge_level": "NOT_ASSESSED",
                "last_updated": None
            }

        profile = self.topic_performance[topic]

        profile["attempts"] += 1
        profile["total_score"] += score
        profile["total_questions"] += total_questions

        profile["accuracy"] = (
            profile["total_score"] / profile["total_questions"]
        ) * 100

        profile["knowledge_level"] = self._classify_knowledge(
            profile["accuracy"]
        )

        profile["last_updated"] = datetime.now(
            timezone.utc
        ).isoformat()

        return self.get_topic_profile(topic)

    @staticmethod
    def _classify_knowledge(accuracy):
        if accuracy >= 85:
            return "ADVANCED"
        elif accuracy >= 70:
            return "PROFICIENT"
        elif accuracy >= 50:
            return "INTERMEDIATE"
        else:
            return "NEEDS_IMPROVEMENT"

    def get_topic_profile(self, topic):
        topic = self._normalize_topic(topic)
        profile = self.topic_performance.get(topic)

        return profile.copy() if profile else None

    def get_full_profile(self):
        return {
            "learner_id": self.learner_id,
            "topics": {
                topic: profile.copy()
                for topic, profile in self.topic_performance.items()
            }
        }
