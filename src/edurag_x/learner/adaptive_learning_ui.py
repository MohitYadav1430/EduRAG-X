import re
import streamlit as st

from src.edurag_x.learner.learner_profile import LearnerProfile
from src.edurag_x.learner.profile_storage import ProfileStorage
from src.edurag_x.learner.adaptive_teaching_engine import AdaptiveTeachingEngine
from src.edurag_x.learner.assessment_engine import AssessmentEngine


def render_adaptive_learning_ui(rag_pipeline=None):
    """
    Render the Adaptive Learning Dashboard.

    Features:
    - Learner profile management
    - Topic-wise assessment performance
    - Learning gap detection
    - Personalized learning path
    - Persistent learner profile storage
    """

    st.header("Adaptive Learning Dashboard")

    st.caption(
        "Track your academic performance, identify learning gaps, "
        "and receive a personalized learning path."
    )

    storage = ProfileStorage(storage_dir="data/learner_profiles")

    # -------------------------------------------------
    # SESSION STATE INITIALIZATION
    # -------------------------------------------------

    if "adaptive_profile" not in st.session_state:
        st.session_state.adaptive_profile = None

    if "adaptive_learner_id" not in st.session_state:
        st.session_state.adaptive_learner_id = None

    # -------------------------------------------------
    # LEARNER PROFILE
    # -------------------------------------------------

    st.subheader("Learner Profile")

    with st.form("adaptive_learner_form"):

        learner_id = st.text_input(
            "Enter Learner ID",
            placeholder="Example: student_001"
        )

        load_profile = st.form_submit_button(
            "Load / Create Profile"
        )

    if load_profile:

        learner_id = learner_id.strip()

        if not re.fullmatch(r"[a-zA-Z0-9_-]+", learner_id):

            st.error(
                "Invalid Learner ID. Use only letters, numbers, "
                "underscores, and hyphens."
            )

        else:

            try:

                profile = storage.load_profile(learner_id)

                if profile is None:
                    profile = LearnerProfile(learner_id)
                    st.success("New learner profile created.")

                else:
                    st.success("Existing learner profile loaded.")

                st.session_state.adaptive_profile = profile
                st.session_state.adaptive_learner_id = learner_id

            except Exception as error:

                st.error(f"Unable to load profile: {error}")

    profile = st.session_state.adaptive_profile

    if profile is None:

        st.info(
            "Enter your Learner ID and load your profile "
            "to access Adaptive Learning features."
        )

        return

    st.divider()

    # -------------------------------------------------
    # LEARNER OVERVIEW
    # -------------------------------------------------

    st.subheader("Learner Performance Overview")

    profile_data = profile.get_full_profile()
    topics = profile_data.get("topics", {})

    if topics:

        total_topics = len(topics)

        average_accuracy = sum(
            topic_data.get("accuracy", 0)
            for topic_data in topics.values()
        ) / total_topics

        advanced_topics = sum(
            1
            for topic_data in topics.values()
            if topic_data.get("knowledge_level") == "ADVANCED"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Topics Assessed", total_topics)

        col2.metric(
            "Average Accuracy",
            f"{average_accuracy:.2f}%"
        )

        col3.metric(
            "Advanced Topics",
            advanced_topics
        )

    else:

        st.info(
            "No assessment records found. "
            "Record your first assessment below."
        )

    # -------------------------------------------------
    # RECORD ASSESSMENT PERFORMANCE
    # -------------------------------------------------

    st.divider()

    st.subheader("Record Assessment Performance")

    st.caption(
        "Enter the result of a completed assessment. "
        "This records performance; it does not generate quiz questions."
    )

    with st.form("adaptive_assessment_form"):

        topic = st.text_input(
            "Topic Name",
            placeholder="Example: Database Management System"
        )

        col1, col2 = st.columns(2)

        with col1:

            total_questions = st.number_input(
                "Total Questions",
                min_value=1,
                max_value=1000,
                value=10,
                step=1
            )

        with col2:

            score = st.number_input(
                "Correct Answers",
                min_value=0,
                max_value=1000,
                value=7,
                step=1
            )

        submit_assessment = st.form_submit_button(
            "Save Assessment Result"
        )

    if submit_assessment:

        topic = topic.strip()

        if not topic:

            st.error("Please enter a topic name.")

        elif score > total_questions:

            st.error(
                "Correct answers cannot exceed total questions."
            )

        else:

            try:

                profile.update_performance(
                    topic=topic,
                    score=int(score),
                    total_questions=int(total_questions)
                )

                storage.save_profile(profile)

                st.success(
                    f"Assessment saved successfully for {topic}."
                )

                st.rerun()

            except Exception as error:

                st.error(
                    f"Unable to save assessment: {error}"
                )

    # -------------------------------------------------
    # PDF-GROUNDED QUIZ ASSESSMENT
    # -------------------------------------------------

    st.divider()
    st.subheader("PDF-Grounded Quiz Assessment")

    st.caption(
        "Generate evidence-grounded MCQs from your uploaded "
        "educational documents and evaluate your understanding."
    )

    if "pending_quiz" not in st.session_state:
        st.session_state.pending_quiz = None

    if "completed_quiz" not in st.session_state:
        st.session_state.completed_quiz = None

    with st.form("pdf_quiz_generation_form"):

        quiz_topic = st.text_input(
            "Quiz Topic",
            placeholder="Example: Database Normalization"
        )

        col1, col2 = st.columns(2)

        with col1:
            quiz_difficulty = st.selectbox(
                "Difficulty",
                ["EASY", "MEDIUM", "HARD"],
                index=1
            )

        with col2:
            quiz_count = st.number_input(
                "Number of Questions",
                min_value=1,
                max_value=10,
                value=5,
                step=1
            )

        generate_quiz = st.form_submit_button(
            "Generate PDF-Based Quiz",
            use_container_width=True
        )

    if generate_quiz:

        quiz_topic = quiz_topic.strip()

        if not quiz_topic:
            st.error("Please enter a quiz topic.")

        elif rag_pipeline is None:
            st.warning(
                "Please upload and process PDF documents "
                "before generating a quiz."
            )

        else:
            try:
                with st.spinner("Generating evidence-grounded quiz..."):

                    quiz_result = rag_pipeline.generate_assessment_questions(
                        topic=quiz_topic,
                        num_questions=int(quiz_count),
                        difficulty=quiz_difficulty,
                        top_k=5
                    )

                if quiz_result.get("status") == "COMPLETED":

                    st.session_state.pending_quiz = {
                        "topic": quiz_topic,
                        "questions": quiz_result.get("questions", [])
                    }

                    st.session_state.completed_quiz = None
                    st.success("Quiz generated successfully.")
                    st.rerun()

                else:
                    st.warning(
                        "Quiz could not be generated. Status: "
                        f"{quiz_result.get('status', 'UNKNOWN')}"
                    )

            except Exception as error:
                st.error(f"Quiz generation failed: {error}")

    pending_quiz = st.session_state.pending_quiz

    if pending_quiz:

        st.markdown("---")
        st.markdown(f"### Quiz: {pending_quiz['topic']}")

        questions = pending_quiz["questions"]

        with st.form("pdf_quiz_submission_form"):

            quiz_answers = []

            for index, question in enumerate(questions):

                st.markdown(
                    f"**Q{index + 1}. {question['question']}**"
                )

                selected_answer = st.radio(
                    "Select your answer:",
                    options=question["options"],
                    index=None,
                    key=f"pdf_quiz_answer_{index}"
                )

                quiz_answers.append(selected_answer)

            submit_quiz = st.form_submit_button(
                "Submit Quiz",
                use_container_width=True
            )

        if submit_quiz:

            if any(answer is None for answer in quiz_answers):

                st.warning("Please answer all questions before submitting.")

            else:
                try:
                    assessment_engine = AssessmentEngine()

                    evaluation = assessment_engine.evaluate_and_update(
                        learner_profile=profile,
                        topic=pending_quiz["topic"],
                        questions=questions,
                        answers=quiz_answers
                    )

                    storage.save_profile(profile)

                    st.session_state.completed_quiz = {
                        "topic": pending_quiz["topic"],
                        "questions": questions,
                        "evaluation": evaluation
                    }

                    st.session_state.pending_quiz = None

                    st.success("Quiz submitted and performance saved.")
                    st.rerun()

                except Exception as error:
                    st.error(f"Quiz evaluation failed: {error}")

    completed_quiz = st.session_state.completed_quiz

    if completed_quiz:

        evaluation = completed_quiz["evaluation"]
        questions = completed_quiz["questions"]

        st.markdown("---")
        st.markdown("### Quiz Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Score",
            f"{evaluation['score']}/{evaluation['total_questions']}"
        )

        col2.metric(
            "Accuracy",
            f"{evaluation['accuracy']:.2f}%"
        )

        col3.metric(
            "Correct Answers",
            evaluation["score"]
        )

        for index, (question, result) in enumerate(
            zip(questions, evaluation["results"])
        ):

            st.markdown(
                f"**Q{index + 1}. {question['question']}**"
            )

            if result["is_correct"]:
                st.success("Your answer is correct.")
            else:
                st.error("Your answer is incorrect.")

            st.write(
                f"Correct Answer: {question['correct_answer']}"
            )

            st.write(
                f"Explanation: {question['explanation']}"
            )

            st.caption(
                f"Evidence: {question['evidence_quote']} | "
                f"Source: {question['source']} | "
                f"Page: {question['page_number']}"
            )
    # -------------------------------------------------
    # TOPIC-WISE PERFORMANCE
    # -------------------------------------------------

    st.divider()

    st.subheader("Topic-wise Performance")

    profile_data = profile.get_full_profile()
    topics = profile_data.get("topics", {})

    if topics:

        performance_data = []

        for topic_name, topic_data in topics.items():

            performance_data.append({

                "Topic": topic_name,

                "Attempts": topic_data.get("attempts", 0),

                "Accuracy": (
                    f"{topic_data.get('accuracy', 0):.2f}%"
                ),

                "Knowledge Level": topic_data.get(
                    "knowledge_level",
                    "UNKNOWN"
                )

            })

        st.dataframe(
            performance_data,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("Your topic-wise performance will appear here.")

    # -------------------------------------------------
    # ADAPTIVE LEARNING PLAN
    # -------------------------------------------------

    st.divider()

    st.subheader("Adaptive Learning Plan")

    try:

        adaptive_engine = AdaptiveTeachingEngine(
            minimum_accuracy=70.0
        )

        learning_plan = adaptive_engine.generate_learning_plan(
            profile.get_full_profile()
        )

        status = learning_plan.get("status")

        if status == "ALL_TOPICS_MASTERED":

            st.success(
                "Excellent! All assessed topics meet "
                "the required accuracy threshold."
            )

            st.write(
                learning_plan.get("message", "")
            )

        else:

            learning_gaps = learning_plan.get(
                "learning_gaps",
                []
            )

            learning_path = learning_plan.get(
                "learning_path",
                []
            )

            st.warning(
                f"Learning gaps detected: {len(learning_gaps)}"
            )

            if learning_gaps:

                st.markdown("#### Identified Learning Gaps")

                gap_data = []

                for gap in learning_gaps:

                    gap_data.append({

                        "Topic": gap.get("topic"),

                        "Accuracy": (
                            f"{gap.get('accuracy', 0):.2f}%"
                        ),

                        "Recommended Action": gap.get(
                            "recommended_action",
                            "PRACTICE"
                        )

                    })

                st.dataframe(
                    gap_data,
                    use_container_width=True,
                    hide_index=True
                )

            if learning_path:

                st.markdown("#### Personalized Learning Path")

                for item in learning_path:

                    sequence = item.get("sequence", "")

                    recommended_topic = item.get("topic", "")

                    accuracy = item.get("accuracy", 0)

                    action = item.get(
                        "recommended_action",
                        ""
                    )

                    description = item.get(
                        "description",
                        ""
                    )

                    with st.expander(
                        f"Step {sequence}: {recommended_topic}"
                    ):

                        st.write(
                            f"Current Accuracy: {accuracy:.2f}%"
                        )

                        st.write(
                            f"Recommended Action: {action}"
                        )

                        st.write(description)

    except Exception as error:

        st.error(
            f"Unable to generate adaptive learning plan: {error}"
        )

    st.divider()

    st.caption(
        "EduRAG-X | Evidence-Aware Adaptive Academic Learning System"
    )
