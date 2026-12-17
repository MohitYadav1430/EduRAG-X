class LearningGapDetector:
    """Identifies weak topics from a learner's knowledge profile."""

    def __init__(self, minimum_accuracy=70.0):
        if (
            isinstance(minimum_accuracy, bool)
            or not isinstance(minimum_accuracy, (int, float))
            or not 0 <= minimum_accuracy <= 100
        ):
            raise ValueError(
                "minimum_accuracy must be between 0 and 100."
            )

        self.minimum_accuracy = float(minimum_accuracy)

    def detect_gaps(self, learner_profile):
        if not isinstance(learner_profile, dict):
            raise ValueError("learner_profile must be a dictionary.")

        topics = learner_profile.get("topics")

        if not isinstance(topics, dict):
            raise ValueError("Learner profile must contain topics.")

        gaps = []

        for topic, performance in topics.items():
            if not isinstance(performance, dict):
                continue

            accuracy = performance.get("accuracy")

            if (
                isinstance(accuracy, bool)
                or not isinstance(accuracy, (int, float))
                or not 0 <= accuracy <= 100
            ):
                continue

            if accuracy < self.minimum_accuracy:
                gaps.append({
                    "topic": topic,
                    "accuracy": accuracy,
                    "knowledge_level": performance.get(
                        "knowledge_level",
                        "UNKNOWN"
                    ),
                    "recommended_action": self._recommend_action(
                        accuracy
                    )
                })

        return sorted(gaps, key=lambda item: item["accuracy"])

    @staticmethod
    def _recommend_action(accuracy):
        if accuracy < 40:
            return "RETEACH_FROM_BASICS"
        elif accuracy < 60:
            return "PROVIDE_FOUNDATIONAL_EXPLANATION"
        else:
            return "PROVIDE_TARGETED_PRACTICE"