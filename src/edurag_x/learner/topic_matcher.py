import re


TOPIC_ALIASES = {
    "dbms": "database management system"
}


def find_best_topic_match(question, topic_profiles):
    """Find the best learner topic matching an academic question."""

    if not isinstance(question, str) or not question.strip():
        return None

    if not isinstance(topic_profiles, dict):
        raise ValueError("topic_profiles must be a dictionary.")

    normalized_question = question.casefold().replace("-", " ")

    for alias, canonical_name in TOPIC_ALIASES.items():
        normalized_question = re.sub(
            rf"\b{re.escape(alias)}\b",
            canonical_name,
            normalized_question
        )

    question_words = set(normalized_question.split())

    best_topic = None
    best_overlap = 0

    for topic_name, topic_data in topic_profiles.items():
        topic_words = set(
            topic_name.casefold().replace("-", " ").split()
        )

        overlap = len(question_words & topic_words)

        if overlap > best_overlap:
            best_overlap = overlap
            best_topic = (topic_name, topic_data)

    if best_topic is None:
        return None

    topic_name, topic_data = best_topic

    return {
        "topic": topic_name,
        "knowledge_level": topic_data.get(
            "knowledge_level", "NOT_ASSESSED"
        ),
        "accuracy": topic_data.get("accuracy", 0)
    }
