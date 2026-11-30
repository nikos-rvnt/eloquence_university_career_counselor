"""In-memory session registry (TTL + max-sessions cap)."""

import threading
import time
import uuid
from typing import TYPE_CHECKING, Dict, Optional

from fastapi import HTTPException

if TYPE_CHECKING:
    from university_counselor import CounselorSession


class SessionManager:
    """
    Registry of active counselor sessions.

    Responsibilities ONLY:
        - create()        : new CounselorSession (optionally with a fixed id)
        - get()           : existing CounselorSession (404/410 on miss/expiry)
        - get_or_create() : convenience for stateful chat endpoints
        - delete()        : remove one
        - clear()         : remove all (shutdown)
        - count()         : active session count

    It does NOT contain dialogue logic. That lives on
    `CounselorSession.send_message()`.
    """

    def __init__(self, ttl_seconds: int = 3600, max_sessions: int = 200):
        self._sessions: Dict[str, "CounselorSession"] = {}
        self._lock = threading.RLock()
        self._ttl = ttl_seconds
        self._max_sessions = max_sessions

    def create(self, session_id: Optional[str] = None) -> "CounselorSession":
        from university_counselor import CounselorSession  # lazy import

        with self._lock:
            self._cleanup_expired()
            if session_id is None:
                session_id = str(uuid.uuid4())
            elif session_id in self._sessions:
                return self._sessions[session_id]
            if len(self._sessions) >= self._max_sessions:
                raise HTTPException(status_code=429, detail="Too many active sessions")
            session = CounselorSession(session_id)
            self._sessions[session_id] = session
            return session

    def get(self, session_id: str) -> "CounselorSession":
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise HTTPException(status_code=404, detail="Session not found")
            if time.time() - session.last_activity > self._ttl:
                del self._sessions[session_id]
                raise HTTPException(status_code=410, detail="Session expired")
            return session

    def get_or_create(self, session_id: str) -> "CounselorSession":
        with self._lock:
            if session_id in self._sessions:
                return self.get(session_id)
            return self.create(session_id=session_id)

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def _cleanup_expired(self) -> None:
        now = time.time()
        expired = [sid for sid, s in self._sessions.items() if now - s.last_activity > self._ttl]
        for sid in expired:
            del self._sessions[sid]
