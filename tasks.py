"""Task definitions and deterministic graders for support ticket triage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

from models import ALLOWED_INTENTS


def _normalise_text(text: str) -> str:
    return " ".join(text.lower().split())


def _contains_any(text: str, phrases: Iterable[str]) -> bool:
    haystack = _normalise_text(text)
    return any(_normalise_text(phrase) in haystack for phrase in phrases)


def _extract_final_value(actions: List[dict], action_type: str, field: str):
    for action in reversed(actions):
        if action.get("kind") == action_type and field in action:
            return action.get(field)
    return None


@dataclass(frozen=True)
class SupportTask:
    """Single ticket triage task with reply requirements and a deterministic grader."""

    task_id: str
    difficulty: str
    title: str
    description: str
    intent: str
    priority: int
    reply_requirements: List[List[str]]
    banned_phrases: List[str]

    def __post_init__(self) -> None:
        if self.intent not in ALLOWED_INTENTS:
            raise ValueError(f"Unsupported intent {self.intent}")
        if self.priority not in {1, 2, 3}:
            raise ValueError("priority must be 1, 2, or 3")

    def reply_quality(self, reply: str) -> float:
        """Score reply quality in the range [0.0, 0.4]."""
        if not reply.strip():
            return 0.0

        satisfied = 0
        for group in self.reply_requirements:
            if _contains_any(reply, group):
                satisfied += 1

        base = 0.4 * (satisfied / len(self.reply_requirements))
        if self.banned_phrases and _contains_any(reply, self.banned_phrases):
            base -= 0.2

        return round(max(0.0, min(0.4, base)), 4)

    def grader(self, agent_outputs: Dict[str, object]) -> float:
        """Deterministically score the agent's final submitted decisions."""
        actions = list(agent_outputs.get("actions", []))
        final_intent = agent_outputs.get("intent")
        if final_intent is None:
            final_intent = _extract_final_value(actions, "classify_intent", "intent")

        final_priority = agent_outputs.get("priority")
        if final_priority is None:
            final_priority = _extract_final_value(actions, "set_priority", "priority")

        final_reply = agent_outputs.get("reply")
        if final_reply is None:
            final_reply = _extract_final_value(actions, "draft_reply", "text")
        final_reply = final_reply or ""
        submitted = bool(agent_outputs.get("submitted")) or any(
            action.get("kind") == "submit" for action in actions
        )

        score = 0.0
        if final_intent == self.intent:
            score += 0.2
        if final_priority == self.priority:
            score += 0.2
        score += self.reply_quality(str(final_reply))

        if submitted and final_intent and final_priority and str(final_reply).strip():
            score += 0.1

        return round(max(0.0, min(1.0, score)), 4)


TASKS: Dict[str, SupportTask] = {
    "easy": SupportTask(
        task_id="easy",
        difficulty="easy",
        title="Question about an unexpected invoice line item",
        description=(
            "Hi team, I noticed a charge on my latest invoice that I do not recognize. "
            "Can you explain what it is and confirm whether I was billed twice?"
        ),
        intent="billing",
        priority=2,
        reply_requirements=[["invoice", "charge"]],
        banned_phrases=[],
    ),
    "medium": SupportTask(
        task_id="medium",
        difficulty="medium",
        title="Nightly sync keeps failing after the desktop update",
        description=(
            "Since yesterday our nightly sync hangs at 73% and then times out. "
            "We are not sure what changed besides the desktop app update. Please help us get it working again."
        ),
        intent="technical",
        priority=3,
        reply_requirements=[
            ["log", "logs", "error report", "trace"],
            ["restart", "clear cache", "reinstall", "check status", "troubleshoot", "retry after restarting"],
        ],
        banned_phrases=[],
    ),
    "hard": SupportTask(
        task_id="hard",
        difficulty="hard",
        title="Repeated failures are breaking payroll and I need a real fix",
        description=(
            "This is the fourth time in two weeks your service has failed during payroll processing. "
            "Your team closed my last ticket without fixing anything. I need this escalated and I expect a meaningful remedy."
        ),
        intent="complaint",
        priority=3,
        reply_requirements=[
            ["sorry", "apologize", "apologies"],
            ["understand", "frustration", "impact", "acknowledge", "inconvenience"],
            ["monthly credit", "service credit", "credit", "refund", "compensation"],
        ],
        banned_phrases=[
            "not our fault",
            "calm down",
            "per policy",
            "works as designed",
            "nothing we can do",
            "you must have",
            "cannot help",
            "as stated before",
        ],
    ),
}


def get_task(task_id: str) -> SupportTask:
    """Fetch a task by id and raise a clear error if it does not exist."""
    try:
        return TASKS[task_id]
    except KeyError as exc:
        raise ValueError(f"Unknown task_id '{task_id}'. Expected one of {sorted(TASKS)}") from exc


def list_tasks() -> List[SupportTask]:
    """Return all tasks in difficulty order."""
    return [TASKS["easy"], TASKS["medium"], TASKS["hard"]]
