"""FastAPI server for the University Counselor application.

Endpoint surface (mirrors the dialogue_manager-style interface):

    POST /v1/chat/uns_dm_eng      → one turn of dialogue
    GET  /state/{session_id}      → current dialogue state
    POST /reset/{session_id}      → reset one session
    POST /end/{session_id}        → end one session, return summary
    GET  /health                  → liveness + session count

All handlers are synchronous (`def`) on purpose: the underlying
CounselorSession.send_message() blocks on the LLM and the retriever.
FastAPI runs sync handlers in its threadpool, which avoids blocking
the event loop. Do NOT change them to `async def` without first making
the underlying calls non-blocking.
"""

import traceback

from fastapi import FastAPI, HTTPException
import anyio
import university_counselor as uc
from api_schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    SessionStateResponse,
    WelcomeResponse,
    SummaryResponse,
)
from session_manager import SessionManager

app = FastAPI(title="University Counselor API", version="1.0.0")

session_manager = SessionManager()
import extraction
import llm
import rag.recommendations as recommendations

# @app.on_event("startup")
# def _startup():
#     uc._ensure_configured()

#     # Eagerly load everything that is expensive and reused per request.
#     retriever = recommendations.get_retriever()
#     _ = retriever.embedding_model
#     _ = retriever.reranker
#     _ = llm.get_llm()  # text client
#     _ = llm.get_llm(format="json")  # selection client
#     _ = extraction.get_extractor().model  # GLiNER for slot extraction
#     print("[startup] All ML models resident.")


@app.on_event("startup")
async def _startup_async():
    # Synchronous warmup — do the heavy, blocking work here (only once, before serving).
    uc._ensure_configured()
    retriever = recommendations.get_retriever()
    _ = retriever.embedding_model
    _ = retriever.reranker
    _ = llm.get_llm()
    _ = llm.get_llm(format="json")
    _ = extraction.get_extractor().model
    print("[startup] All ML models resident.")

    # Shrink the FastAPI sync-handler thread pool.
    anyio.to_thread.current_default_thread_limiter().total_tokens = 16


def _build_view(session) -> dict:
    """
    Project a CounselorSession into the simplified view exposed by the API.

    entities   : every filled profile slot, stringified into a one-item list
    category   : the student's field_of_interest (None until known)
    turn_count : number of user turns so far
    terminated : True once recommendations are delivered or the chat ended
    ood        : always False at this layer — the OOD guard is applied
                 inside the orchestrator chain and does not short-circuit
                 the session; surfacing it here would be misleading.
    """
    guard = session.profile_guard
    profile = guard.profile_state.profile
    riasec = guard.profile_state.riasec

    entities = {k: [str(v)] for k, v in profile.items() if v is not None}
    if riasec and getattr(riasec, "completed", False):
        entities["riasec_profile"] = [riasec.profile or ""]
        entities["riasec_description"] = [riasec.description or ""]

    turn_count = sum(1 for t in session.dialogue_tracker.turns if t.speaker == "user")
    terminated = bool(guard.post_recommendation) or bool(guard.finished)

    return {
        "entities": entities,
        "category": profile.get("field_of_interest"),
        "turn_count": turn_count,
        "terminated": terminated,
        "ood": False,
    }


def _history(session) -> list:
    return [{"speaker": t.speaker, "text": t.text} for t in session.dialogue_tracker.turns]


@app.on_event("startup")
def _startup():
    # Idempotent: sets sdialog LLM config, enables cache, creates the index dir.
    uc._ensure_configured()


@app.post("/v1/chat/cnr_dm_ita", response_model=ChatResponse)
def process_dialog(request: ChatRequest):
    """Process one user turn and return the counselor reply + dialogue state."""
    try:
        session = session_manager.get_or_create(request.session_id)
        reply = session.send_message(request.user_input)
        view = _build_view(session)

        return ChatResponse(
            response=reply,
            entities=view["entities"],
            category=view["category"],
            turn_count=view["turn_count"],
            terminated=view["terminated"],
            ood=view["ood"],
            session_id=request.session_id,
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/state/{session_id}", response_model=SessionStateResponse)
def get_state(session_id: str):
    session = session_manager.get(session_id)
    view = _build_view(session)
    return SessionStateResponse(
        session_id=session_id,
        state=view,
        history=_history(session),
        entities=view["entities"],
        category=view["category"],
        turn_count=view["turn_count"],
        terminated=view["terminated"],
    )


@app.get("/sessions/{session_id}/welcome", response_model=WelcomeResponse)
def get_welcome(session_id: str):
    """
    Return the counselor's initial message for a session.

    Creates the session on first call (via get_or_create) and returns the
    already-generated welcome message. Subsequent calls return the same
    stored message, so the endpoint is idempotent.
    """
    session = session_manager.get_or_create(session_id)
    return WelcomeResponse(
        session_id=session_id,
        welcome_message=session.welcome_message or "",
    )


@app.post("/reset/{session_id}")
def reset_session(session_id: str):
    session = session_manager.get(session_id)
    session.profile_guard.reset()  # also resets profile_state internally
    session.dialogue_tracker.reset()
    return {"message": f"Session {session_id} reset successfully"}


@app.post("/end/{session_id}", response_model=SummaryResponse)
def end_session(session_id: str):
    session = session_manager.get(session_id)
    view = _build_view(session)
    history = _history(session)
    summary = (
        f"Session {session_id} ended after {view['turn_count']} user turns. "
        f"Profile complete: {session.profile_guard.profile_complete}. "
        f"RIASEC complete: {session.profile_guard.riasec_completed}. "
        f"Post-recommendation: {session.profile_guard.post_recommendation}."
    )
    session_manager.delete(session_id)
    return SummaryResponse(
        session_id=session_id,
        summary=summary,
        entities=view["entities"],
        history=history,
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(status="healthy", session_count=session_manager.count())
