from src.edurag_x.learner.learning_gap_detector import LearningGapDetector
from src.edurag_x.learner.learning_path_recommender import LearningPathRecommender


class AdaptiveTeachingEngine:
    """Coordinates learner analysis and personalized learning recommendations."""

    def __init__(self, minimum_accuracy=70.0):
        self.gap_detector = LearningGapDetector(minimum_accuracy)
        self.path_recommender = LearningPathRecommender()

    def generate_learning_plan(self, learner_profile):
        if not isinstance(learner_profile, dict):
            raise ValueError("learner_profile must be a dictionary.")

        gaps = self.gap_detector.detect_gaps(learner_profile)
        learning_path = self.path_recommender.recommend(gaps)

        if not learning_path:
            status = "ALL_TOPICS_MASTERED"
            message = "The learner is performing well across all topics."
        else:
            status = "LEARNING_GAPS_FOUND"
            message = "A personalized learning plan has been generated."

        return {
            "learner_id": learner_profile.get("learner_id"),
            "status": status,
            "message": message,
            "learning_gaps": gaps,
            "learning_path": learning_path,
            "total_topics_to_improve": len(gaps)
        }