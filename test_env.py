"""Basic tests for the support ticket triage environment."""

from env import SupportTicketTriageEnv
from models import SupportAction
from tasks import TASKS


def test_reset_returns_initial_observation() -> None:
    env = SupportTicketTriageEnv(task_id="easy")
    observation = env.reset()

    assert observation.task_id == "easy"
    assert observation.ticket_title == TASKS["easy"].title
    assert observation.steps_taken == 0
    assert observation.done is False


def test_happy_path_reward_is_positive_and_done_on_submit() -> None:
    env = SupportTicketTriageEnv(task_id="medium")
    env.reset()

    env.step(SupportAction(kind="classify_intent", intent="technical"))
    env.step(SupportAction(kind="set_priority", priority=3))
    _, reward, done, info = env.step(
        SupportAction(
            kind="draft_reply",
            text="Please send the latest logs and try restarting the desktop app while we investigate.",
        )
    )

    assert reward > 0
    assert done is False
    assert info["task_score"] >= 0.8

    _, submit_reward, done, info = env.step(SupportAction(kind="submit"))

    assert done is True
    assert submit_reward >= 0
    assert info["task_score"] >= 0.9


def test_hard_task_reply_with_banned_phrase_loses_quality() -> None:
    task = TASKS["hard"]
    score = task.reply_quality(
        "I'm sorry for the issue. I understand the impact and can offer a monthly credit, but this is not our fault."
    )
    assert 0.0 <= score < 0.4
