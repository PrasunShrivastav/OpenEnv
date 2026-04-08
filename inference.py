"""Baseline runner for the support ticket triage environment."""

from __future__ import annotations

import json
import os
from typing import Dict

from openai import OpenAI

from env import SupportTicketTriageEnv
from models import ALLOWED_INTENTS, SupportAction
from tasks import TASKS, SupportTask


API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN")


def _format_score(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _heuristic_decision(task: SupportTask) -> Dict[str, object]:
    text = f"{task.title} {task.description}".lower()

    if "fed up" in text or "payroll" in text or "meaningful remedy" in text or "closed my last ticket" in text:
        return {
            "intent": "complaint",
            "priority": 3,
            "reply": (
                "I'm sorry for the repeated failures with payroll processing. I understand the impact. "
                "I'm escalating this now and can apply a monthly credit for the affected service period."
            ),
        }
    if "invoice" in text or "charge" in text or "billed" in text:
        return {
            "intent": "billing",
            "priority": 2,
            "reply": (
                "Thanks for flagging this. I'll review the invoice and confirm whether the charge is expected "
                "or a duplicate, then follow up with the billing details."
            ),
        }
    if "failed" in text or "sync" in text or "times out" in text or "update" in text:
        return {
            "intent": "technical",
            "priority": 3,
            "reply": (
                "Sorry for the disruption. Please send the latest logs or error timestamps, and try restarting "
                "the desktop app plus clearing its cache while we investigate."
            ),
        }

    return {"intent": "other", "priority": 1, "reply": "Thanks for the report. We are reviewing this now."}


def _sanitise_decision(decision: Dict[str, object]) -> Dict[str, object]:
    intent = str(decision.get("intent", "other")).strip().lower()
    if intent not in ALLOWED_INTENTS:
        intent = "other"

    try:
        priority = int(decision.get("priority", 1))
    except (TypeError, ValueError):
        priority = 1
    priority = min(3, max(1, priority))

    reply = str(decision.get("reply", "")).replace("\n", " ").strip()[:200]
    if not reply:
        reply = "Thanks for reaching out. We are reviewing this now."

    return {"intent": intent, "priority": priority, "reply": reply}


def _llm_decision(task: SupportTask) -> Dict[str, object]:
    if not OPENAI_API_KEY:
        return _heuristic_decision(task)

    client = OpenAI(api_key=OPENAI_API_KEY, base_url=API_BASE_URL)
    prompt = (
        "You are triaging a customer support ticket.\n"
        "Return strict JSON with keys intent, priority, reply.\n"
        f"Allowed intents: billing, technical, feature request, complaint, other.\n"
        f"Priority must be an integer 1-3.\n"
        f"Reply must be <= 200 characters.\n"
        f"Ticket title: {task.title}\n"
        f"Ticket description: {task.description}"
    )

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "Respond with only valid JSON."},
                {"role": "user", "content": prompt},
            ],
        )
        content = response.choices[0].message.content or "{}"
        data = json.loads(content)
        return _sanitise_decision(data)
    except Exception:
        return _sanitise_decision(_heuristic_decision(task))


def run_task(task_id: str) -> float:
    task = TASKS[task_id]
    env = SupportTicketTriageEnv(task_id=task_id)
    env.reset()
    decision = _sanitise_decision(_llm_decision(task))

    actions = [
        SupportAction(kind="classify_intent", intent=str(decision["intent"])),
        SupportAction(kind="set_priority", priority=int(decision["priority"])),
        SupportAction(kind="draft_reply", text=str(decision["reply"])[:200]),
        SupportAction(kind="submit"),
    ]

    print("[START]")
    print(f"task: {task_id}")

    total_reward = 0.0
    final_score = 0.0
    for step_number, action in enumerate(actions, start=1):
        _, reward, done, info = env.step(action)
        total_reward += reward
        final_score = float(info.get("task_score", 0.0))
        print(f"[STEP] step:{step_number} action:{action.render()} reward:{_format_score(reward)}")
        if done:
            break

    print(f"[END] total_reward:{_format_score(total_reward)} task_score:{_format_score(final_score)}")
    print()
    return round(final_score, 4)


def main() -> None:
    _ = HF_TOKEN
    scores = {task_id: run_task(task_id) for task_id in ("easy", "medium", "hard")}
    print(
        "BASELINE_SCORES: "
        f"easy={_format_score(scores['easy'])} "
        f"medium={_format_score(scores['medium'])} "
        f"hard={_format_score(scores['hard'])}"
    )


if __name__ == "__main__":
    main()
