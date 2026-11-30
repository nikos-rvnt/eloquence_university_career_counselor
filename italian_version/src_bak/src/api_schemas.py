"""Pydantic schemas for the University Counselor HTTP API.

Shapes intentionally mirror the dialogue_manager-style interface:
a single chat endpoint plus state / reset / end / health.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    user_input: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field(default="default", min_length=1, max_length=128)


class ChatResponse(BaseModel):
    response: str
    entities: Dict[str, List[str]] = Field(default_factory=dict)
    category: Optional[str] = None
    turn_count: int = 0
    terminated: bool = False
    ood: bool = False
    session_id: str


class SessionStateResponse(BaseModel):
    session_id: str
    state: Dict[str, Any] = Field(default_factory=dict)
    history: List[Dict[str, str]] = Field(default_factory=list)
    entities: Dict[str, List[str]] = Field(default_factory=dict)
    category: Optional[str] = None
    turn_count: int = 0
    terminated: bool = False


class WelcomeResponse(BaseModel):
    session_id: str
    welcome_message: str


class SummaryResponse(BaseModel):
    session_id: str
    summary: str
    entities: Dict[str, List[str]] = Field(default_factory=dict)
    history: List[Dict[str, str]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    session_count: int
