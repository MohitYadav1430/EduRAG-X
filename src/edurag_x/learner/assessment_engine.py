class AssessmentEngine:
    """Evaluates learner answers and updates knowledge performance."""

    def evaluate_answers(self, questions, answers):
        if not isinstance(questions, list) or not questions:
            raise ValueError("Questions must be a non-empty list.")

        if not isinstance(answers, list):
            raise ValueError("Answers must be a list.")

        if len(questions) != len(answers):
            raise ValueError(
                "Questions and answers must have equal length."
            )

        results = []
        score = 0

        for index, (question, answer) in enumerate(
            zip(questions, answers), start=1
        ):
            if not isinstance(question, dict):
                raise ValueError("Each question must be a dictionary.")

            correct_answer = question.get("correct_answer")

            if correct_answer is None:
                raise ValueError(
                    f"Question {index} has no correct answer."
                )

            is_correct = (
                isinstance(answer, str)
                and answer.strip().casefold()
                == str(correct_answer).strip().casefold()
            )

            if is_correct:
                score += 1

            results.append({
                "question_number": index,
                "is_correct": is_correct,
                "correct_answer": correct_answer
            })

        total_questions = len(questions)
        accuracy = (score / total_questions) * 100

        return {
            "score": score,
            "total_questions": total_questions,
            "accuracy": accuracy,
            "results": results
        }

    def evaluate_and_update(
        self,
        learner_profile,
        topic,
        questions,
        answers
    ):
        evaluation = self.evaluate_answers(questions, answers)

        learner_profile.update_performance(
            topic,
            evaluation["score"],
            evaluation["total_questions"]
        )

        evaluation["topic_profile"] = (
            learner_profile.get_topic_profile(topic)
        )

        return evaluation