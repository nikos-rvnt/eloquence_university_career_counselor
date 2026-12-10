import os
import traceback
import json
import re
import threading
import time
import logging

logger = logging.getLogger(__name__)

os.environ.setdefault("HF_HOME", "/app/.cache/huggingface")
os.environ.setdefault("HF_HUB_CACHE", "/app/.cache/huggingface/hub")
os.environ.setdefault("TRANSFORMERS_CACHE", "/app/.cache/huggingface/transformers")
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", "/app/.cache/huggingface/sentence_transformers")
# the following are enbaled after the models have been downloaded
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sdialog
from sdialog.agents import Agent
from sdialog.personas import Persona
from sdialog.server import Server
from sdialog.orchestrators import (
    BaseOrchestrator,
    BasePersistentOrchestrator,
    LengthOrchestrator,
    SimpleReflexOrchestrator,
)
from sdialog.evaluation import LLMJudgeYesNo
from functools import lru_cache
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.messages import SystemMessage, HumanMessage

import rag.recommendations as recommendations
import extraction
import llm
import config
import models


def configure_application():
    sdialog.config.llm(f"ollama:{config.MODEL_URI}", base_url=config.OLLAMA_BASE_URL)
    sdialog.config.cache(True)

    os.makedirs(config.INDEX_CACHE_DIR, exist_ok=True)


# Italian + English farewell tokens (word-boundary matched, case-insensitive).
_farewell_re = re.compile(
    r"\b(bye|goodbye|quit|exit|ciao|arrivederci|addio|basta|esci|chiudi)\b",
    re.IGNORECASE,
)

_main_llm = None
_main_llm_lock = threading.Lock()  # ensure thread-safe singleton initialization


def get_main_llm():
    """Process-wide LLM singleton, shared across all sessions."""
    global _main_llm
    if _main_llm is None:
        with _main_llm_lock:
            if _main_llm is None:
                print("[server] Loading main LLM...")
                _main_llm = llm.get_llm()
    return _main_llm


_app_configured = False


def _ensure_configured() -> None:
    """Run `configure_application()` exactly once per process."""
    global _app_configured
    if _app_configured:
        return
    configure_application()
    _app_configured = True


# schema
REQUIRED_SLOTS = {
    "gender": {
        "description": "The student's gender, only if explicitly stated.",
        "required": False,
    },
    "name": {
        "description": "The student's first name, only if explicitly stated.",
        "required": True,
    },
    "region": {
        "description": (
            "The student's Italian home macro-region. "
            "Infer the macro-region from an explicitly mentioned city, "
            "province, or area when possible. "
            "Canonical values are: north, center, south, islands."
        ),
        "required": True,
    },
    "field_of_interest": {
        "description": ("The academic subject or university study area the student " "wants to study."),
        "required": True,
    },
    "academic_background": {
        "description": (
            "The student's current or completed educational level, "
            "such as high school, bachelor's degree, master's degree, "
            "engineering degree, or PhD."
        ),
        "required": True,
    },
    "mobility_preference": {
        "description": (
            "The student's willingness to relocate for university. Use strict_local, nearby_ok, or italy_ok."
        ),
        "required": True,
    },
    "career_goal": {
        "description": ("The professional or academic goal after graduation."),
        "required": True,
    },
}

ENTITY_DESCRIPTIONS = {
    "NAME": "The first name of the user, if mentioned.",
    "REGION": "Macro-region of Italy where the user lives, such as north, center, south, islands.",
    "FIELD_OF_INTEREST": "University study area or academic interest such as computer science, psychology, arts, environmental science.",
    "CAREER_GOAL": "Career plans after graduation such as research, industry, clinical practice, education, consulting, or public sector.",
    "ACADEMIC_BACKGROUND": "Current or previous educational background such as high school, scientific high school, bachelor's degree, master's degree, engineering degree.",
    "MOBILITY_PREFERENCE": "Preference regarding the willingness of the user to relocate or not for university studies.",
}

SLOT_ORDER = ["name", "academic_background", "field_of_interest", "career_goal", "region", "mobility_preference"]

slot_parser = PydanticOutputParser(pydantic_object=models.SlotExtraction)
# format_instructions = slot_parser.get_format_instructions()

CONFIRMATION_THRESHOLD = 0.6


def check_profile_completeness(profile_state: models.UserProfileState):
    """Check whether all required user profile slots are filled."""
    missing = []
    for slot in SLOT_ORDER:
        if REQUIRED_SLOTS[slot]["required"] and profile_state.profile[slot] is None:
            missing.append(slot)

    return {
        "complete": len(missing) == 0,
        "missing_slots": missing,
        "profile": profile_state.profile,
        "confidence": profile_state.confidence,
    }


def get_counseling_policy():
    """Return the counseling policy, slot order, and required profile fields."""
    return {
        "goal": "Collect student profile and recommend suitable university departments.",
        "required_slots": REQUIRED_SLOTS,
        "slot_order": SLOT_ORDER,
        "style": "Ask one concise question at a time.",
        "rag": "Use retrieved university information to generate grounded recommendations.",
    }


class OutOfDomainGuardOrchestrator(BaseOrchestrator):
    """
    Out Of Domain Orchestrator: Detects if the user's latest request is unrelated to university counseling topics.
    If so, instructs the system to politely remind the user about the system's role and redirect the conversation.
    """

    def __init__(self, dialogue_tracker, model=None):
        super().__init__()

        self.dialogue_tracker = dialogue_tracker
        self.model = model

        self.judgeyesno = LLMJudgeYesNo(
            """
Is the user's latest request unrelated to:
- university studies
- degree selection
- academic interests
- educational background
- university mobility
- career counseling
- region of current living in Italy

Consider carefully what the system previously asked:
{{last_system}}

Here is the user's latest utterance:
{{utterance}}
""",
            reason=True,
            model=model,
        )

    def instruct(self, dialog, utterance):

        if utterance is None:
            return None

        last_system = self.dialogue_tracker.get_last_system_turn() or ""
        try:
            result = self.judgeyesno.judge(dialog, last_system=last_system, utterance=utterance)
            # print("OOD result: ", result)
            if result.positive:
                return "Politely explain that you only assist with university and career counseling."
        except Exception as e:
            # print("OOD ERROR:", repr(e))
            # print("OOD ERROR TYPE:", type(e))
            traceback.print_exc()

        return None


_FOLLOWUP_SYSTEM_PROMPT = """You are a university career counselor answering a follow-up question about recommendations you have already given.

Your job:
1. If the student is asking whether they are personally capable of / prepared for / suited to the recommended programmes, answer that directly and honestly. Explicitly connect your answer to:
   - their academic background,
   - their field of interest,
   - their career goal,
   - their RIASEC interest profile (if present),
   - the previous "why_it_matches" reasoning for each programme.
2. If the student is asking a factual question about one of the recommended programmes (degree level, region, content, etc.), answer only using what is documented in the "why_it_matches" reasoning.
3. If the question requires information that is not present in the supplied context (specific admission requirements, exact maths prerequisites, workload figures, rankings, employment rates, scholarships, deadlines, etc.), say so clearly and recommend checking the programme's official admission page or contacting an academic advisor.
4. If the question is off-topic, politely say so and offer to continue discussing the recommended programmes.

Strict rules:
- Do not invent admission requirements, exams, grades, curricula, workload figures, career outcomes, scholarships, or rankings.
- Do not promise admission. Do not guarantee success.
- Do not use the student's name or gender as a suitability factor.
- Do not invent new programmes or universities.
- Keep the answer to 3-6 sentences and address the student directly as "you".
- Do not repeat the full recommendation list verbatim.
"""


class ProfileCollectionOrchestrator(BasePersistentOrchestrator):
    """
    User Profile Collection Orchestrator: Manages the collection of user profile information,
    RIASEC interest assessment, and recommendation generation.
    """

    def __init__(self, dialogue_tracker: models.DialogueTurnsTracker):
        super().__init__()

        self.profile_state = models.UserProfileState()
        self.dialogue_tracker = dialogue_tracker

        self.finished = False
        self.post_recommendation = False
        self.started = False
        self._boot_message_sent = False

        # explicit state for the recommendation phase.
        self.profile_complete = False
        self.recommendation_ready = False
        self.recommendation_text = None

        # Used by the Agent postprocessor to force the grounded recommendation text to be returned verbatim.
        self.force_recommendation_response = False

        # RIASEC phase state
        self.riasec_completed = False
        self.current_riasec_idx = 0  # index of the question just asked [0,7] --> 8 = done
        self.riasec_goodbye_pending = False

        # Store the RAG result so follow-up questions can be answered with the same evidence that produced the recommendations.
        self.rag_result = None

        # Follow-up Q&A state (post-recommendation).
        self.followup_response_text = None
        self.force_followup_response = False

        # Force the exact RIASEC question text through the postprocessor.
        self.riasec_response_text = None
        self.force_riasec_response = False

        self.riasec_completed = False
        self.current_riasec_idx = 0
        self.riasec_goodbye_pending = False

        self.rag_result = None

    def reset(self):
        super().reset()

        self.riasec_completed = False
        self.current_riasec_idx = 0
        self.riasec_goodbye_pending = False

        self.riasec_response_text = None
        self.force_riasec_response = False

        self.rag_result = None
        self.followup_response_text = None
        self.force_followup_response = False

        self.finished = False
        self.post_recommendation = False
        self.started = False
        self._boot_message_sent = False

        self.profile_complete = False
        self.recommendation_ready = False
        self.recommendation_text = None
        self.force_recommendation_response = False

        self.profile_state.reset()

    def get_welcome_message(self):
        """
        Returns the welcome message to be sent to the user when the conversation starts.
        """
        if not self._boot_message_sent:
            self._boot_message_sent = True
            self.started = True
            self.profile_state.reset()
            return (
                "Hello! I help students choose university programs based on "
                "their background, interests, goals and constraints.\n\n"
                "Would you introduce yourself by telling me your first name "
                "and what is your current educational background?"
            )

        return None

    def evaluate_profile_completeness(self):
        return check_profile_completeness(self.profile_state)

    def recommend(self):
        return recommendations.retrieve_universities(self.profile_state.profile, riasec=self.profile_state.riasec)

    def lowest_confidence_filled_slot(self):
        """
        Returns the slot with the lowest confidence among the filled slots,
         or None if all filled slots have confidence above the threshold.
        """
        candidates = [
            slot
            for slot in SLOT_ORDER
            if self.profile_state.profile.get(slot) is not None
            and self.profile_state.confidence.get(slot, 0.0) < CONFIRMATION_THRESHOLD
        ]

        if not candidates:
            return None

        return min(candidates, key=lambda s: self.profile_state.confidence.get(s, 0.0))

    def generate_question(self, missing_slots):
        """
        Determines which slot(s) to ask about next, based on SLOT_ORDER and the list of missing slots.
         Returns a string starting with "[REPHRASE] " so that the Agent will rephrase it naturally.
        """
        # If both academic_background and field_of_interest are missing, ask them together.
        if "academic_background" in missing_slots and "field_of_interest" in missing_slots:
            hint = (
                "Ask the student about their current educational background "
                "(e.g., high school, bachelor's, master's) and which study areas interest them most."
            )
            return f"[REPHRASE] {hint}"

        # If both region and mobility_preference are missing, ask them together.
        if "region" in missing_slots and "mobility_preference" in missing_slots:
            hint = (
                "Ask the student which area of Italy they live in and whether they are willing "
                "to relocate for university studies."
            )
            return f"[REPHRASE] {hint}"

        # Ask the first missing slot according to SLOT_ORDER
        for slot in SLOT_ORDER:
            if slot in missing_slots:
                # Mapping from slot to hint content
                slot_hints = {
                    "name": ("Ask the student for their first name."),
                    "academic_background": (
                        "Ask the student about their current educational background "
                        "(e.g., high school, bachelor's, master's, PhD)."
                    ),
                    "field_of_interest": (
                        "Ask the student which subjects or study areas interest them most "
                        "(e.g., computer science, medicine, engineering, arts)."
                    ),
                    "career_goal": (
                        "Ask the student what they would like to do professionally after graduation "
                        "(e.g., research, industry, teaching, clinical practice)."
                    ),
                    "region": (
                        "Ask the student which area of Italy they currently live in "
                        "(e.g., north, center, south, islands)."
                    ),
                    "mobility_preference": (
                        "Ask the student if they are willing to relocate for university studies "
                        "(e.g., stay local, willing to move, can go anywhere)."
                    ),
                }
                hint = slot_hints[slot]
                return f"[REPHRASE] {hint}"

    # #### RIASEC helpers functions
    def _build_riasec_question(self, idx: int, is_first: bool = False, is_retry: bool = False) -> str:
        """
        Build the exact RIASEC question text and force it through the postprocessor.
        The Agent is no longer relied on to rephrase: it is only asked to produce
        *some* non-empty output, which is then replaced verbatim.
        """
        question = extraction.RIASEC_QUESTIONS[idx]
        total = len(extraction.RIASEC_QUESTIONS)
        options_lines = (
            "\nOptions: \n- Strongly dislike: -2\n- Dislike: -1\n- Neutral: 0\n- Like: 1\n- Strongly like: 2"
        )

        progress = f"[Question {idx + 1}/{total}]"
        parts: list[str] = []

        if is_retry:
            parts.append(
                "I'm sorry, I didn't catch that. Please answer using one of "
                "the five options or a number from -2 to 2."
            )
        elif is_first:
            parts.append(
                "Thank you! Your profile is now complete. "
                f"To help me recommend suitable university programmes, I will ask you {total} "
                "short questions about your interests. Please answer each one using a "
                "5-point scale: Strongly dislike, Dislike, Neutral, Like, or Strongly like."
            )

        parts.append(f"{progress} {question}")
        parts.append(options_lines)

        body = "\n\n".join(parts)

        # Bypass the Agent for the question text itself.
        self.riasec_response_text = body
        self.force_riasec_response = True

        return (
            f"[REPHRASE] Present this exact RIASEC question to the user, "
            f"keeping every word, the options, and the progress indicator "
            f"unchanged:\n\n{body}"
        )

    def _handle_riasec_turn(self, utterance: str):
        """Process one turn while the RIASEC phase is active."""

        total = len(extraction.RIASEC_QUESTIONS)
        remaining = total - self.current_riasec_idx

        # Confirmation state: the previous turn was goodbye-like
        if self.riasec_goodbye_pending:
            if self._is_goodbye(utterance):
                # Second goodbye in a row → let finish_reflex close the chat.
                return None
            # Anything else → treat as "continue". Fall through.
            self.riasec_goodbye_pending = False

        # Goodbye-like input mid-phase: ask for confirmation
        elif self._is_goodbye(utterance):
            self.riasec_goodbye_pending = True
            # Return a NON-None instruction so finish_reflex cannot override.
            return (
                f"I understand you may want to end the conversation. "
                f"You still have {remaining} interest question(s) "
                f"before I can generate accurate recommendations. "
                "Do you want to continue, or really say goodbye?"
            )

        # Normal answer: interpret it
        valence = extraction.interpret_riasec_answer(self.current_riasec_idx, utterance)
        if valence is None:
            # Uninterpretable answer → re-ask the SAME question with a hint.
            return self._build_riasec_question(self.current_riasec_idx, is_retry=True)

        self.profile_state.riasec.valences[self.current_riasec_idx] = valence
        self.current_riasec_idx += 1

        if self.current_riasec_idx >= total:
            return self._finalize_riasec_and_recommend()

        return self._build_riasec_question(self.current_riasec_idx, is_first=False)

    def _finalize_riasec_and_recommend(self):
        """Compute scores + profile, persist on profile_state, run the RAG."""
        riasec = self.profile_state.riasec

        scores = extraction.compute_riasec_scores(riasec.valences)
        profile_code, description, confidence = extraction.compute_riasec_profile(scores)

        riasec.scores = scores
        riasec.profile = profile_code
        riasec.description = description
        riasec.confidence = confidence
        riasec.completed = True

        print("\n[riasec] valences:", riasec.valences)
        print("[riasec] scores:", scores)
        print(f"[riasec] profile={profile_code} | confidence={confidence:.3f}")
        print(f"[riasec] description: {description}\n")

        self.riasec_completed = True
        return self._generate_recommendations()

    def _is_goodbye(self, utterance: str) -> bool:
        """Detect if the user's utterance is a goodbye or exit request."""
        text = utterance.casefold().strip()
        return any(phrase in text for phrase in ["bye", "goodbye", "quit", "exit", "stop", "end the conversation"])

    def _is_recommendation_followup(self, utterance: str) -> bool:
        """
        Detect requests for recommendations after profile collection without requiring another LLM call.
        """
        text = utterance.casefold()

        phrases = [
            "waiting for your recommendations",
            "waiting for recommendations",
            "where are the recommendations",
            "where are my recommendations",
            "show me the recommendations",
            "show me the recommendation",
            "give me the recommendations",
            "give me the recommendation",
            "recommendations please",
            "still waiting",
            "i am waiting",
            "i'm waiting",
            "hurry up",
        ]

        return any(phrase in text for phrase in phrases)

    def _generate_recommendation_followup_answer(self, utterance: str) -> str:
        """
        Answer a follow-up question about the already-delivered recommendations, in particular capability/suitability questions
        ("Am I really capable of studying X?", "Do I have the right background?", "Is this too hard for me?").

        The answer is grounded in:
          - the collected student profile,
          - the RIASEC profile,
          - the previously generated per-programme reasoning (`why_it_matches`) in `self.rag_result["validated_departments"]`.

        The method must not invent admission requirements, curricula, workloads, or career outcomes that are not present in the
        supplied context.
        """
        profile = self.profile_state.profile
        riasec = self.profile_state.riasec

        riasec_view = None
        if riasec and getattr(riasec, "completed", False):
            riasec_view = {
                "profile": riasec.profile,
                "description": riasec.description,
                "scores": riasec.scores,
                "confidence": riasec.confidence,
            }

        validated = (self.rag_result or {}).get("validated_departments", []) or []
        recommendations_view = [
            {
                "university": rec.get("university"),
                "course": rec.get("course"),
                "course_code": rec.get("course_code"),
                "degree": rec.get("degree"),
                "region": rec.get("region"),
                "why_it_matches": rec.get("why_it_matches"),
            }
            for rec in validated
        ]

        recent_context = self.dialogue_tracker.get_recent_context(max_turns=6)

        user_content = f"""STUDENT PROFILE:
{json.dumps(profile, ensure_ascii=False, indent=2)}

RIASEC INTEREST PROFILE:
{json.dumps(riasec_view, ensure_ascii=False, indent=2) if riasec_view else "(no RIASEC data)"}

RECOMMENDED PROGRAMMES (with prior grounded reasoning):
{json.dumps(recommendations_view, ensure_ascii=False, indent=2)}

RECENT DIALOGUE (for context, latest last):
{recent_context}

STUDENT'S QUESTION:
"{utterance}"

Return ONLY the answer text.
"""

        try:
            answer_llm = llm.get_llm()
            response = answer_llm.invoke(
                [SystemMessage(content=_FOLLOWUP_SYSTEM_PROMPT), HumanMessage(content=user_content)]
            )
            text = response.content if hasattr(response, "content") else str(response)
            text = str(text).strip()
            if not text:
                raise ValueError("The follow-up model returned an empty response.")
            return text
        except Exception as exc:
            print("[followup] Generation error:", exc)
            return (
                "I don't have enough specific information in the retrieved "
                "programme data to answer that precisely. I recommend reviewing "
                "the official admission requirements of the programmes above "
                "and, if possible, speaking with an academic advisor."
            )

    def _generate_recommendations(self):
        """
        -> Run the recommendation pipeline exactly once when possible.
        - On success, the grounded recommendation text is stored so it can be returned verbatim on the current or a later recommendation request.
        - On failure, profile collection is not restarted. A subsequent recommendation request can retry the RAG pipeline.
        """
        try:
            rag_result = self.recommend()
            self.rag_result = rag_result  # keep it for follow-up Q&A
            recommendation_text = str(rag_result.get("recommendations", "")).strip()

            if not recommendation_text:
                recommendation_text = (
                    "I'm sorry, but I could not generate the university recommendations from the available documents."
                )

            self.recommendation_text = recommendation_text
            self.recommendation_ready = True
            self.force_recommendation_response = True
            self.finished = True
            self.post_recommendation = True

            return recommendation_text

        except Exception as exc:
            print("Recommendation generation error:", exc)

            self.recommendation_text = (
                "I'm sorry, but I am currently unable to retrieve the university recommendations."
                " Please ask for the recommendations again."
            )
            self.recommendation_ready = False
            self.force_recommendation_response = True

            self.finished = False

            return self.recommendation_text

    def instruct(self, dialog, utterance):

        if utterance is None or utterance.strip() == "":
            if not self.started:
                self.started = True
                self.profile_state.reset()

                return (
                    "Hello! I help students choose university programs based "
                    "on their background, interests, goals and constraints.\n\n"
                    "What is your current educational background and which "
                    "study areas interest you most?"
                )

            return None

        # --> Post-recommendation phase
        if self.post_recommendation:

            text = (utterance or "").casefold().strip()
            # 1. goodbye / acknowledgement → close politely
            closing_markers = [
                "bye",
                "goodbye",
                "quit",
                "exit",
                "stop",
                "thank you",
                "thanks",
                "thankyou",
                "ok thank you",
                "ok, thank you",
                "that's all",
                "that is all",
                "no thanks",
                "no, thanks",
                "no thank you",
                "no, thank you",
                "all good",
                "i'm good",
                "im good",
            ]

            if any(marker in text for marker in closing_markers):
                self.post_recommendation = False
                self.force_recommendation_response = False
                self.force_followup_response = False  #
                return "You're welcome, and good luck with your studies! If you need anything else in the future, feel free to ask. Goodbye!"

            # 2. Follow-up questions about the recommendations → repeat them verbatim
            if self._is_recommendation_followup(utterance):
                self.force_recommendation_response = True
                self.force_followup_response = False
                return None

            # 3. Any other utterance → grounded follow-up answer.
            #    This covers capability/suitability questions as well as
            #    programme-content questions. Off-topic questions are
            #    expected to be filtered upstream by the OOD guard; if one
            #    slips through, the prompt handles it gracefully.
            answer = self._generate_recommendation_followup_answer(utterance)
            self.followup_response_text = answer
            self.force_followup_response = True
            self.force_recommendation_response = False
            return answer

        # --> Legacy finished branch
        if self.finished:
            if self._is_recommendation_followup(utterance):
                self.force_recommendation_response = True
                self.force_followup_response = False
            else:
                # Reset both flags so a stale response cannot be replayed on an
                # unrelated later turn.
                self.force_recommendation_response = False
                self.force_followup_response = False
            return None

        # --> RIASEC phase
        # Profile is complete but RIASEC is still running.
        if self.profile_complete and not self.riasec_completed:
            return self._handle_riasec_turn(utterance)

        # Now Profile and RIASEC are both complete. Reaching this branch means the previous `_generate_recommendations()`
        # call failed, so we retry the RAG without re-asking any question.
        if self.profile_complete and self.riasec_completed:
            if self._is_goodbye(utterance):
                return None
            return self._generate_recommendations()

        #  profile collection
        extraction.update_profile_from_text(
            utterance, profile_state=self.profile_state, dialogue_tracker=self.dialogue_tracker
        )

        evaluation = self.evaluate_profile_completeness()
        if evaluation["complete"]:
            # Infer gender from the user's name (unchanged).
            extraction.complete_gender_slot(self.profile_state)

            # Profile complete → enter the RIASEC phase instead of the RAG.
            self.profile_complete = True
            self.current_riasec_idx = 0

            return self._build_riasec_question(idx=0, is_first=True)

        # Ask for confirmation if a filled slot has insufficient confidence.
        low_conf_slot = self.lowest_confidence_filled_slot()
        if low_conf_slot is not None and self.profile_state.profile.get(low_conf_slot) is not None:
            pretty = low_conf_slot.replace("_", " ")

            return (
                f"Just to confirm, I understood your {pretty} as "
                f"'{self.profile_state.profile[low_conf_slot]}'. Is that correct?"
            )

        missing_slots = evaluation["missing_slots"]
        if missing_slots:
            return self.generate_question(missing_slots)

        return None


class SecureLengthOrchestrator(LengthOrchestrator):
    def instruct(self, dialog, utterance):
        if dialog is None:
            return None
        return super().instruct(dialog, utterance)


def make_postprocess_fn(guard: ProfileCollectionOrchestrator):
    def postprocess(output_text: str) -> str:
        if guard.force_riasec_response and guard.riasec_response_text:
            guard.force_riasec_response = False
            return guard.riasec_response_text

        if guard.force_recommendation_response and guard.recommendation_text:
            guard.force_recommendation_response = False
            return guard.recommendation_text

        if guard.force_followup_response and guard.followup_response_text:
            guard.force_followup_response = False
            return guard.followup_response_text

        return output_text

    return postprocess


class CounselorSession:
    """
    One user conversation.

    Owns its own orchestrator instances and sdialog Agent, but shares the
    underlying LLM and RAG models via their module-level singletons.
    Thread-safe via a per-session lock.
    """

    def __init__(self, session_id: str):
        _ensure_configured()

        self.session_id = session_id
        self.dialogue_tracker = models.DialogueTurnsTracker()
        self.profile_guard = ProfileCollectionOrchestrator(self.dialogue_tracker)
        self.created_at = time.time()
        self.last_activity = self.created_at
        self._lock = threading.Lock()

        # Welcome message is generated at session creation so the HTTP
        # response to POST /sessions already contains it.
        self.welcome_message = self.profile_guard.get_welcome_message()
        if self.welcome_message:
            self.dialogue_tracker.add_system_turn(self.welcome_message)

        # Build the agent chain eagerly. The Agent holds a reference to the
        # shared LLM and to this session's own profile_guard, so each session
        # has its own postprocess_fn bound via make_postprocess_fn().
        self._agent_chain = self._build_agent_chain()

    def _build_agent_chain(self):
        main_llm = get_main_llm()

        ood_guard = OutOfDomainGuardOrchestrator(self.dialogue_tracker, model=main_llm)
        length_guard = SecureLengthOrchestrator(min=5, max=20)
        finish_reflex = SimpleReflexOrchestrator(
            condition=lambda utt: bool(_farewell_re.search(utt or "")),
            instruction=(
                "Thank you for using the University Career Counseling service. " "I hope I helped you. Goodbye."
            ),
        )

        agent = Agent(
            persona=Persona(
                name="University Career Counselor",
                role=(
                    "You are a university career counselor.\n\n"
                    "The application controls profile collection, the RIASEC interest "
                    "assessment, and university recommendations through deterministic "
                    "orchestrators.\n\n"
                    "After the student completes their profile, you will ask them 8 short "
                    "self-reflection questions about their interests. Each question uses "
                    "a 5-point Likert scale (Strongly dislike, Dislike, Neutral, Like, "
                    "Strongly like). Their answers are used to compute a RIASEC interest "
                    "profile (Realistic, Investigative, Artistic, Social, Enterprising, "
                    "Conventional), which informs the university recommendations.\n\n"
                    "When you receive an instruction starting with '[REPHRASE]', rephrase "
                    "it into a natural, friendly question without changing its meaning. "
                    "When a RIASEC question is given, keep the question wording and the "
                    "five Likert options unchanged.\n\n"
                    "Do NOT ask anything other than the instructed questions you are given.\n\n"
                    "Do NOT invent university names, programmes, degrees, regions, or "
                    "recommendation results.\n\n"
                ),
            ),
            name="Counselor",
            think=False,
            response_details=(
                "Be concise, professional, and ask only one question at a time based on "
                "the given slot order, the missing slots, and the current RIASEC question "
                "index."
            ),
            tools=[get_counseling_policy],
            model=main_llm,
            postprocess_fn=make_postprocess_fn(self.profile_guard),
        )

        return agent | ood_guard | self.profile_guard | length_guard | finish_reflex

    def send_message(self, text: str) -> str:
        with self._lock:
            self.last_activity = time.time()
            self.dialogue_tracker.add_user_turn(text)
            try:
                reply = self._agent_chain(text)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Counselor chain error")
                reply = "I'm sorry, an error occurred while processing the message. " f"Please try again. ({exc})"

            if not reply:
                # Should not happen once RIASEC questions are forced through the
                # postprocessor, but if it does, keep the conversation in sync.
                if not self.profile_guard.riasec_completed and self.profile_guard.profile_complete:
                    # Mid-RIASEC: re-display the current question.
                    idx = self.profile_guard.current_riasec_idx
                    reply = self.profile_guard._build_riasec_question(idx)
                    # After the assignment above, force flag is set; the postprocessor
                    # will replace the [REPHRASE] text with the exact question.
                else:
                    reply = "Sorry, I didn't catch that. Could you rephrase?"

            self.dialogue_tracker.add_system_turn(reply)
            return reply


# name remained as a CLI mode (single-process, no server)
if __name__ == "__main__":

    _ensure_configured()

    import threading as _threading

    def _warmup_models():
        try:
            print("[warmup] Loading GLiNER...")
            extraction.get_extractor().model
            print("[warmup] Loading retriever models...")
            retriever = recommendations.get_retriever()
            _ = retriever.embedding_model
            _ = retriever.reranker
            print("[warmup] All models ready.")
        except Exception as exc:  # noqa: BLE001
            print("[warmup] Warm-up failed:", exc)

    _threading.Thread(target=_warmup_models, daemon=True).start()

    session = CounselorSession(session_id="cli")

    print("\n\nUniversity Career Counselor is running...\n")
    if session.welcome_message:
        print("Counselor:", session.welcome_message)

    exit_commands = {
        "quit",
        "exit",
        "bye bye",
        "bye",
        "goodbye",
        "thank you",
        "thanks",
        "ciao",
        "arrivederci",
        "addio",
    }

    while True:
        try:
            user_text = input("User: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if user_text.strip().lower() in exit_commands:
            break

        reply = session.send_message(user_text)
        print("Counselor:", reply)
