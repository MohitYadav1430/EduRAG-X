class LearningPathRecommender:
    """Recommends a learning sequence based on knowledge gaps."""

    def __init__(self):
        self.action_priority = {
            "RETEACH_FROM_BASICS": 1,
            "PROVIDE_FOUNDATIONAL_EXPLANATION": 2,
            "PROVIDE_TARGETED_PRACTICE": 3
        }

    def recommend(self, learning_gaps):
        if not isinstance(learning_gaps, list):
            raise ValueError("learning_gaps must be a list.")

        recommendations = []

        for gap in learning_gaps:
            if not isinstance(gap, dict):
                raise ValueError("Each learning gap must be a dictionary.")

            topic = gap.get("topic")
            accuracy = gap.get("accuracy")

            if not isinstance(topic, str) or not topic.strip():
                raise ValueError("Each gap must contain a valid topic.")

            if (
                isinstance(accuracy, bool)
                or not isinstance(accuracy, (int, float))
                or not 0 <= accuracy <= 100
            ):
                raise ValueError("Invalid topic accuracy.")

            if accuracy < 40:
                action = "RETEACH_FROM_BASICS"
                description = "Start with fundamental concepts."
            elif accuracy < 60:
                action = "PROVIDE_FOUNDATIONAL_EXPLANATION"
                description = "Review core concepts with examples."
            else:
                action = "PROVIDE_TARGETED_PRACTICE"
                description = "Practice questions on weak subtopics."

            recommendations.append({
                "topic": topic.strip(),
                "accuracy": accuracy,
                "priority": self.action_priority[action],
                "recommended_action": action,
                "description": description
            })

        recommendations.sort(
            key=lambda item: (item["priority"], item["accuracy"])
        )

        for index, item in enumerate(recommendations, start=1):
            item["sequence"] = index

        return recommendations