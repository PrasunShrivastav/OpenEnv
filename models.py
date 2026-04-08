"""Pydantic models for the support ticket triage environment."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


ALLOWED_INTENTS = ("billing", "technical", "feature request", "complaint", "other")


class SupportAction(BaseModel):
    """Action taken by the agent in the environment."""

    kind: Literal["classify_intent", "set_priority", "draft_reply", "submit"]
    intent: Optional[str] = None
    priority: Optional[int] = None
    text: Optional[str] = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def validate_payload(self) -> "SupportAction":
        """Ensure the payload matches the selected action kind."""
        if self.kind == "classify_intent":
            if self.intent not in ALLOWED_INTENTS:
                raise ValueError(f"intent must be one of {ALLOWED_INTENTS}")
            if self.priority is not None or self.text is not None:
                raise ValueError("classify_intent only accepts the intent field")
        elif self.kind == "set_priority":
            if self.priority not in {1, 2, 3}:
                raise ValueError("priority must be 1, 2, or 3")
            if self.intent is not None or self.text is not None:
                raise ValueError("set_priority only accepts the priority field")
        elif self.kind == "draft_reply":
            if not self.text or not self.text.strip():
                raise ValueError("draft_reply requires non-empty text")
            if len(self.text.strip()) > 200:
                raise ValueError("reply text must be 200 characters or fewer")
            if self.intent is not None or self.priority is not None:
                raise ValueError("draft_reply only accepts the text field")
        elif self.kind == "submit":
            if any(value is not None for value in (self.intent, self.priority, self.text)):
                raise ValueError("submit does not accept payload fields")
        return self

    def canonical(self) -> str:
        """Return a stable string used for repeated-action detection."""
        if self.kind == "classify_intent":
            return f"{self.kind}:{self.intent}"
        if self.kind == "set_priority":
            return f"{self.kind}:{self.priority}"
        if self.kind == "draft_reply":
            return f"{self.kind}:{(self.text or '').strip()}"
        return self.kind

    def render(self) -> str:
        """Return the action in a compact human-readable format."""
        if self.kind == "classify_intent":
            return f"classify_intent({self.intent})"
        if self.kind == "set_priority":
            return f"set_priority({self.priority})"
        if self.kind == "draft_reply":
            cleaned = (self.text or "").replace("\n", " ").strip()
            return f"draft_reply({cleaned})"
        return "submit()"


class SupportObservation(BaseModel):
    """Observation returned after reset and each environment step."""

    task_id: str
    difficulty: str
    ticket_title: str
    ticket_description: str
    available_intents: List[str] = Field(default_factory=lambda: list(ALLOWED_INTENTS))
    previous_actions: List[str] = Field(default_factory=list)
    decision_log: List[str] = Field(default_factory=list)
    reward_history: List[float] = Field(default_factory=list)
    steps_taken: int = 0
    steps_remaining: int = 0
    done: bool = False


class RewardModel(BaseModel):
    """Structured reward metadata for introspection and API responses."""

    value: float = 0.0
    raw_value: float = 0.0
    cumulative: float = 0.0
    breakdown: Dict[str, float] = Field(default_factory=dict)


class ResetRequest(BaseModel):
    """Request body for switching tasks during reset."""

    task_id: Optional[str] = None
