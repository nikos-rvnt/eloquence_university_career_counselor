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
from functools import lru_cache  # noqa: F401
from pydantic import BaseModel  # noqa: F401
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
    r"\b(bye|goodbye|quit|exit|ciao|arrivederci|addio|basta|esci|chiudi|termina)\b",
    re.IGNORECASE,
)

_main_llm = None
_main_llm_lock = threading.Lock()


def get_main_llm():
    """LLM singleton, condiviso tra tutte le sessioni del processo."""
    global _main_llm
    if _main_llm is None:
        with _main_llm_lock:
            if _main_llm is None:  # double-checked
                print("[server] Loading main LLM...")
                _main_llm = llm.get_llm()
    return _main_llm


_app_configured = False


def _ensure_configured() -> None:
    """Esegue `configure_application()` una sola volta per processo."""
    global _app_configured
    if _app_configured:
        return
    configure_application()
    _app_configured = True


# schema
REQUIRED_SLOTS = {
    "gender": {
        "description": "Il genere dello studente, solo se dichiarato esplicitamente.",
        "required": False,
    },
    "name": {
        "description": "Il nome proprio dello studente, solo se dichiarato esplicitamente.",
        "required": True,
    },
    "region": {
        "description": (
            "La macro-regione italiana di residenza dello studente. "
            "Deduci la macro-regione da una città, provincia o area menzionata esplicitamente. "
            "Valori canonici: north, center, south, islands."
        ),
        "required": True,
    },
    "field_of_interest": {
        "description": "La materia accademica o l'area di studio universitario che lo studente vuole studiare.",
        "required": True,
    },
    "academic_background": {
        "description": (
            "Il livello di istruzione attuale o completato dello studente, "
            "come diploma di scuola superiore, laurea triennale, laurea magistrale, "
            "laurea in ingegneria o dottorato."
        ),
        "required": True,
    },
    "mobility_preference": {
        "description": (
            "La disponibilità dello studente a trasferirsi per l'università. " "Usa strict_local, nearby_ok o italy_ok."
        ),
        "required": True,
    },
    "career_goal": {
        "description": "L'obiettivo professionale o accademico dopo la laurea.",
        "required": True,
    },
}

ENTITY_DESCRIPTIONS = {
    "NAME": "Il nome proprio dell'utente, se menzionato.",
    "REGION": "Macro-regione italiana in cui vive l'utente: nord, centro, sud, isole.",
    "FIELD_OF_INTEREST": "Area di studio universitaria o interesse accademico, ad esempio informatica, psicologia, arte, scienze ambientali.",
    "CAREER_GOAL": "Obiettivi professionali dopo la laurea: ricerca, industria, pratica clinica, insegnamento, consulenza, settore pubblico.",
    "ACADEMIC_BACKGROUND": "Livello di istruzione attuale o precedente: diploma di scuola superiore, liceo scientifico, laurea triennale, laurea magistrale, laurea in ingegneria.",
    "MOBILITY_PREFERENCE": "Preferenza sulla disponibilità dell'utente a trasferirsi o meno per gli studi universitari.",
}

SLOT_ORDER = ["name", "academic_background", "field_of_interest", "career_goal", "region", "mobility_preference"]

slot_parser = PydanticOutputParser(pydantic_object=models.SlotExtraction)
# format_instructions = slot_parser.get_format_instructions()


CONFIRMATION_THRESHOLD = 0.6


def check_profile_completeness(profile_state: models.UserProfileState):
    """Verifica che tutti gli slot obbligatori del profilo siano compilati."""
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
    """Restituisce la policy di orientamento, l'ordine degli slot e i campi obbligatori."""
    return {
        "goal": "Raccogliere il profilo dello studente e consigliare dipartimenti universitari adatti.",
        "required_slots": REQUIRED_SLOTS,
        "slot_order": SLOT_ORDER,
        "style": "Poni una sola domanda concisa alla volta, sempre in italiano.",
        "rag": "Usa le informazioni universitarie recuperate per generare raccomandazioni fondate.",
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
Rispondi sempre e solo in italiano, indipendentemente dalla lingua del testo seguente.
La richiesta più recente dell'utente è estranea ai seguenti ambiti?
- studi universitari
- scelta del corso di laurea
- interessi accademici
- background educativo
- mobilità universitaria
- orientamento professionale
- regione di residenza in Italia

Considera con attenzione cosa il sistema ha chiesto in precedenza:
{{last_system}}

Ecco l'ultima frase dell'utente:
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
                return "Spiega con gentilezza che puoi assistere solo con orientamento universitario e professionale."
        except Exception as e:
            # print("OOD ERROR:", repr(e))
            # print("OOD ERROR TYPE:", type(e))
            traceback.print_exc()

        return None


_FOLLOWUP_SYSTEM_PROMPT = """Rispondi sempre e solo in italiano, indipendentemente dalla lingua del testo seguente.

Sei un consulente universitario che risponde a una domanda di approfondimento
su raccomandazioni già fornite.

Il tuo compito:
1. Se lo studente chiede se è personalmente capace / preparato / adatto ai
   programmi consigliati, rispondi in modo diretto e onesto. Collega
   esplicitamente la tua risposta a:
   - il suo background accademico,
   - il suo campo di interesse,
   - il suo obiettivo professionale,
   - il suo profilo di interessi RIASEC (se presente),
   - il ragionamento precedente "why_it_matches" per ogni programma.
2. Se lo studente pone una domanda fattuale su uno dei programmi consigliati
   (livello della laurea, regione, contenuto, ecc.), rispondi solo usando
   quanto documentato nel ragionamento "why_it_matches".
3. Se la domanda richiede informazioni non presenti nel contesto fornito
   (requisiti specifici di ammissione, prerequisiti matematici esatti,
   carico di lavoro, classifiche, tassi di occupazione, borse di studio,
   scadenze, ecc.), dillo chiaramente e consiglia di consultare la pagina
   ufficiale delle ammissioni del programma o di contattare un tutor
   accademico.
4. Se la domanda è fuori tema, dillo con cortesia e offriti di continuare
   a parlare dei programmi consigliati.

Regole rigide:
- Non inventare requisiti di ammissione, esami, voti, curricula, carichi di
  lavoro, sbocchi professionali, borse di studio o classifiche.
- Non promettere l'ammissione. Non garantire il successo.
- Non usare il nome o il genere dello studente come fattore di idoneità.
- Non inventare nuovi programmi o università.
- Mantieni la risposta tra 3 e 6 frasi e rivolgiti allo studente con "tu".
- Non ripetere l'intero elenco delle raccomandazioni parola per parola.
"""


class ProfileCollectionOrchestrator(BasePersistentOrchestrator):
    """
    Orchestratore di raccolta profilo: gestisce profilo, RIASEC e raccomandazioni.
    """

    def __init__(self, dialogue_tracker: models.DialogueTurnsTracker):
        super().__init__()

        self.profile_state = models.UserProfileState()
        self.dialogue_tracker = dialogue_tracker

        self.finished = False
        self.post_recommendation = False
        self.started = False
        self._boot_message_sent = False

        self.profile_complete = False
        self.recommendation_ready = False
        self.recommendation_text = None
        self.force_recommendation_response = False

        self.riasec_completed = False
        self.current_riasec_idx = 0
        self.riasec_goodbye_pending = False

        self.rag_result = None

        self.followup_response_text = None
        self.force_followup_response = False

        self.riasec_response_text = None
        self.force_riasec_response = False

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
        if not self._boot_message_sent:
            self._boot_message_sent = True
            self.started = True
            self.profile_state.reset()

            return (
                "Ciao! Aiuto gli studenti a scegliere il percorso universitario "
                "in base al loro background, ai loro interessi, obiettivi e vincoli.\n\n"
                "Ti va di presentarti dicendomi il tuo nome e qual è il tuo "
                "attuale percorso di studi?"
            )

        return None

    def evaluate_profile_completeness(self):
        return check_profile_completeness(self.profile_state)

    def recommend(self):
        return recommendations.retrieve_universities(self.profile_state.profile, riasec=self.profile_state.riasec)

    def lowest_confidence_filled_slot(self):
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
        Restituisce un'istruzione `[REPHRASE] …` che l'Agent trasformerà in una
        domanda naturale.
        """
        if "academic_background" in missing_slots and "field_of_interest" in missing_slots:
            hint = (
                "Chiedi allo studente il suo percorso di studi attuale "
                "(es. liceo, laurea triennale, laurea magistrale) e quali aree "
                "di studio lo interessano di più."
            )
            return f"[REPHRASE] {hint}"

        if "region" in missing_slots and "mobility_preference" in missing_slots:
            hint = (
                "Chiedi allo studente in quale area d'Italia vive e se è disposto "
                "a trasferirsi per gli studi universitari."
            )
            return f"[REPHRASE] {hint}"

        for slot in SLOT_ORDER:
            if slot in missing_slots:
                slot_hints = {
                    "name": "Chiedi allo studente il suo nome.",
                    "academic_background": (
                        "Chiedi allo studente il suo percorso di studi attuale "
                        "(es. liceo, laurea triennale, laurea magistrale, dottorato)."
                    ),
                    "field_of_interest": (
                        "Chiedi allo studente quali materie o aree di studio lo "
                        "interessano di più (es. informatica, medicina, ingegneria, arte)."
                    ),
                    "career_goal": (
                        "Chiedi allo studente cosa vorrebbe fare professionalmente "
                        "dopo la laurea (es. ricerca, industria, insegnamento, pratica clinica)."
                    ),
                    "region": (
                        "Chiedi allo studente in quale area d'Italia vive attualmente "
                        "(es. nord, centro, sud, isole)."
                    ),
                    "mobility_preference": (
                        "Chiedi allo studente se è disposto a trasferirsi per gli studi "
                        "universitari (es. restare in zona, spostarsi, andare ovunque)."
                    ),
                }
                hint = slot_hints[slot]
                return f"[REPHRASE] {hint}"

        return None

    # riasec q
    def _build_riasec_question(self, idx: int, is_first: bool = False, is_retry: bool = False) -> str:
        """
        Costruisce il testo esatto della domanda RIASEC e lo forza tramite il
        postprocessor. L'Agent non deve riformulare: il suo output viene
        sostituito dal testo esatto.
        """
        question = extraction.RIASEC_QUESTIONS[idx]
        options = extraction.LIKERT_OPTIONS_TEXT
        total = len(extraction.RIASEC_QUESTIONS)
        progress = f"[Domanda {idx + 1}/{total}]"

        # Labels in a bulleted list, without internal numbering.
        options_lines = "\n".join(f"- {o.strip()}" for o in options.split(","))

        parts: list[str] = []
        if is_retry:
            parts.append(
                "Mi dispiace, ma non sono riuscito a registrare la tua risposta "
                "precedente. Potresti rispondere di nuovo scegliendo una delle "
                "cinque opzioni o indicando un numero da 1 a 5?"
            )
        elif is_first:
            parts.append(
                "Grazie! Il tuo profilo è ora completo. "
                f"Ti farò {total} brevi domande sui tuoi interessi per abbinarti "
                "ai programmi universitari più adatti. Rispondi usando una delle "
                "cinque opzioni."
            )

        body = f"{progress} {question}\n\n{options_lines}"
        full_text = ("\n\n".join(parts) + "\n\n" + body) if parts else body

        # Force the exact text through the postprocessor.
        self.riasec_response_text = full_text
        self.force_riasec_response = True

        return (
            f"[REPHRASE] Presenta all'utente questa esatta domanda RIASEC, "
            f"mantenendo invariate ogni parola, le opzioni e l'indicatore di "
            f"progresso:\n\n{full_text}"
        )

    def _handle_riasec_turn(self, utterance: str):
        """Gestisce un turno durante la fase RIASEC."""
        total = len(extraction.RIASEC_QUESTIONS)
        remaining = total - self.current_riasec_idx

        if self.riasec_goodbye_pending:
            if self._is_goodbye(utterance):
                return None
            self.riasec_goodbye_pending = False
        elif self._is_goodbye(utterance):
            self.riasec_goodbye_pending = True
            return (
                f"Capisco che potresti voler concludere la conversazione. "
                f"Ti restano ancora {remaining} domanda/e sugli interessi "
                "prima che io possa generare raccomandazioni accurate. "
                "Vuoi continuare o preferisci davvero dire arrivederci?"
            )

        idx = self.current_riasec_idx
        print(f"[riasec] Answer for Q{idx + 1}/{total}: {utterance!r}")

        valence = extraction.interpret_riasec_answer(idx, utterance)
        print(f"[riasec] Q{idx + 1}/{total} valence = {valence}")

        if valence is None:
            return self._build_riasec_question(idx, is_retry=True)

        self.profile_state.riasec.valences[idx] = valence
        self.current_riasec_idx = idx + 1
        print(f"[riasec] Recorded. Progress = {self.current_riasec_idx}/{total}")

        if self.current_riasec_idx >= total:
            return self._finalize_riasec_and_recommend()

        return self._build_riasec_question(self.current_riasec_idx, is_first=False)

    def _finalize_riasec_and_recommend(self):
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

    # utility
    def _is_goodbye(self, utterance: str) -> bool:
        """Rileva un saluto o richiesta di uscita, con word-boundary e cap di lunghezza."""
        if not utterance:
            return False
        text = utterance.casefold().strip()
        if len(text) > 40:
            return False
        return bool(_farewell_re.search(text))

    def _is_recommendation_followup(self, utterance: str) -> bool:
        """Rileva richieste esplicite di ripetere l'elenco delle raccomandazioni."""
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
            "aspetto le raccomandazioni",
            "aspetto le tue raccomandazioni",
            "dove sono le raccomandazioni",
            "dove sono i consigli",
            "mostrami le raccomandazioni",
            "mostrami i consigli",
            "dammi le raccomandazioni",
            "dammi i consigli",
            "raccomandazioni per favore",
            "consigli per favore",
            "sto aspettando",
            "aspetto ancora",
            "ancora in attesa",
        ]
        return any(phrase in text for phrase in phrases)

    def _generate_recommendation_followup_answer(self, utterance: str) -> str:
        """
        Risponde a una domanda di approfondimento sulle raccomandazioni,
        in particolare su idoneità/capacità, ancorandosi al profilo, al RIASEC
        e ai precedenti `why_it_matches`.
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

        user_content = f"""PROFILO DELLO STUDENTE:
{json.dumps(profile, ensure_ascii=False, indent=2)}

PROFILO DI INTERESSI RIASEC:
{json.dumps(riasec_view, ensure_ascii=False, indent=2) if riasec_view else "(nessun dato RIASEC)"}

PROGRAMMI CONSIGLIATI (con ragionamento fondato precedente):
{json.dumps(recommendations_view, ensure_ascii=False, indent=2)}

DIALOGO RECENTE (il più recente in fondo):
{recent_context}

DOMANDA DELLO STUDENTE:
"{utterance}"

Restituisci SOLO il testo della risposta, senza premesse né markdown.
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
                "Non ho informazioni specifiche sufficienti nei dati recuperati "
                "sui programmi per rispondere con precisione. Ti consiglio di "
                "consultare i requisiti di ammissione ufficiali dei programmi "
                "sopra indicati e, se possibile, di parlare con un tutor accademico."
            )

    def _generate_recommendations(self):
        try:
            rag_result = self.recommend()
            self.rag_result = rag_result
            recommendation_text = str(rag_result.get("recommendations", "")).strip()

            if not recommendation_text:
                recommendation_text = (
                    "Mi dispiace, ma non sono riuscito a generare le "
                    "raccomandazioni universitarie dai documenti disponibili."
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
                "Mi dispiace, al momento non riesco a recuperare le raccomandazioni "
                "universitarie. Ti chiedo di richiederle di nuovo."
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
                    "Ciao! Aiuto gli studenti a scegliere il percorso universitario "
                    "in base al loro background, ai loro interessi, obiettivi e vincoli.\n\n"
                    "Qual è il tuo attuale percorso di studi e quali aree di studio "
                    "ti interessano di più?"
                )
            return None

        # Post-recommendation
        if self.post_recommendation:
            text = (utterance or "").casefold().strip()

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
                "ciao",
                "arrivederci",
                "addio",
                "basta",
                "esci",
                "chiudi",
                "grazie",
                "va bene grazie",
                "ok grazie",
                "tutto bene",
                "è tutto",
                "e tutto",
                "non grazie",
                "no grazie",
                "sono a posto",
            ]
            if any(marker in text for marker in closing_markers):
                self.post_recommendation = False
                self.force_recommendation_response = False
                self.force_followup_response = False
                return (
                    "Prego, e in bocca al lupo per i tuoi studi! "
                    "Se in futuro avrai bisogno di altro, scrivimi pure. "
                    "Arrivederci!"
                )

            if self._is_recommendation_followup(utterance):
                self.force_recommendation_response = True
                self.force_followup_response = False
                return None

            answer = self._generate_recommendation_followup_answer(utterance)
            self.followup_response_text = answer
            self.force_followup_response = True
            self.force_recommendation_response = False
            return answer

        # Legacy finished branch
        if self.finished:
            if self._is_recommendation_followup(utterance):
                self.force_recommendation_response = True
                self.force_followup_response = False
            else:
                self.force_recommendation_response = False
                self.force_followup_response = False
            return None

        # RIASEC
        if self.profile_complete and not self.riasec_completed:
            return self._handle_riasec_turn(utterance)

        if self.profile_complete and self.riasec_completed:
            if self._is_goodbye(utterance):
                return None
            return self._generate_recommendations()

        # update profile
        extraction.update_profile_from_text(
            utterance,
            profile_state=self.profile_state,
            dialogue_tracker=self.dialogue_tracker,
        )

        evaluation = self.evaluate_profile_completeness()
        if evaluation["complete"]:
            extraction.complete_gender_slot(self.profile_state)
            self.profile_complete = True
            self.current_riasec_idx = 0
            return self._build_riasec_question(idx=0, is_first=True)

        low_conf_slot = self.lowest_confidence_filled_slot()
        if low_conf_slot is not None and self.profile_state.profile.get(low_conf_slot) is not None:
            pretty = low_conf_slot.replace("_", " ")
            return (
                f"Confermo solo per sicurezza: ho capito il tuo {pretty} come "
                f"'{self.profile_state.profile[low_conf_slot]}'. È corretto?"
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
    """
    Returns a postprocessor linked to a specific orchestrator.
    The RIASEC text, the list of recommendations, and the in-depth response
    must be returned to the user verbatim.
    """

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
    It has its own orchestrators and its own Agent, but shares LLMs and
    RAG models via module singletons. It is thread-safe, thanks to a
    per-session lock.
    """

    def __init__(self, session_id: str):
        _ensure_configured()

        self.session_id = session_id
        self.dialogue_tracker = models.DialogueTurnsTracker()
        self.profile_guard = ProfileCollectionOrchestrator(self.dialogue_tracker)
        self.created_at = time.time()
        self.last_activity = self.created_at
        self._lock = threading.Lock()

        self.welcome_message = self.profile_guard.get_welcome_message()
        if self.welcome_message:
            self.dialogue_tracker.add_system_turn(self.welcome_message)

        self._agent_chain = self._build_agent_chain()

    def _build_agent_chain(self):
        main_llm = get_main_llm()

        ood_guard = OutOfDomainGuardOrchestrator(self.dialogue_tracker, model=main_llm)
        length_guard = SecureLengthOrchestrator(min=5, max=20)
        finish_reflex = SimpleReflexOrchestrator(
            condition=lambda utt: bool(_farewell_re.search(utt or "")),
            instruction=(
                "Grazie per aver utilizzato il servizio di orientamento universitario. "
                "Spero di esserti stato utile. Arrivederci!"
            ),
        )

        agent = Agent(
            persona=Persona(
                name="Consulente Universitario",
                role=(
                    "Sei un consulente di orientamento universitario. "
                    "Rispondi sempre e solo in italiano, indipendentemente dalla lingua "
                    "in cui ti rivolgi l'utente o in cui sono scritti i prompt di sistema.\n\n"
                    "L'applicazione controlla la raccolta del profilo, la valutazione "
                    "degli interessi RIASEC e le raccomandazioni universitarie tramite "
                    "orchestratori deterministici.\n\n"
                    "Dopo che lo studente ha completato il profilo, gli farai 8 brevi "
                    "domande di autoriflessione sui suoi interessi. Ogni domanda usa una "
                    "scala Likert a 5 punti (Fortemente in disaccordo, In disaccordo, "
                    "Neutro, D'accordo, Fortemente d'accordo). Le risposte servono a "
                    "calcolare un profilo di interessi RIASEC (Realistico, Investigativo, "
                    "Artistico, Sociale, Intraprendente, Convenzionale), che informa le "
                    "raccomandazioni universitarie.\n\n"
                    "Quando ricevi un'istruzione che inizia con '[REPHRASE]', riformulala "
                    "in una domanda naturale e amichevole senza cambiarne il significato. "
                    "Quando ti viene data una domanda RIASEC, mantieni invariati il testo "
                    "della domanda e le cinque opzioni Likert.\n\n"
                    "Non fare domande diverse da quelle che ti vengono indicate.\n\n"
                    "Non inventare nomi di università, programmi, lauree, regioni o "
                    "risultati di raccomandazione.\n\n"
                ),
            ),
            name="Counselor",
            think=False,
            response_details=(
                "Sii conciso, professionale e poni una sola domanda alla volta in base "
                "all'ordine degli slot, agli slot mancanti e all'indice corrente delle "
                "domande RIASEC. Rispondi sempre in italiano."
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
                reply = (
                    "Mi dispiace, si è verificato un errore durante l'elaborazione " f"del messaggio. Riprova. ({exc})"
                )

            if not reply:
                if not self.profile_guard.riasec_completed and self.profile_guard.profile_complete:
                    idx = self.profile_guard.current_riasec_idx
                    reply = self.profile_guard._build_riasec_question(idx)
                else:
                    reply = "Mi dispiace, non ho capito. Potresti riformulare?"

            self.dialogue_tracker.add_system_turn(reply)
            return reply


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
        "basta",
        "esci",
        "chiudi",
        "grazie",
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
