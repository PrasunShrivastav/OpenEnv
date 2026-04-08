"""OpenEnv-compatible customer support ticket triage environment."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError

from models import RewardModel, SupportAction, SupportObservation
from tasks import SupportTask, get_task


class SupportTicketTriageEnv:
    """Environment for support ticket triage and response prioritisation."""

    max_steps = 10

    def __init__(self, task_id: str = "easy") -> None:
        self.current_task: SupportTask = get_task(task_id)
        self.task_id = task_id
        self.reset(task_id=task_id)

    def reset(self, task_id: Optional[str] = None) -> SupportObservation:
        """Reset the episode and return the initial observation."""
        if task_id is not None:
            self.current_task = get_task(task_id)
            self.task_id = task_id

        self.step_count = 0
        self.done = False
        self.current_intent: Optional[str] = None
        self.current_priority: Optional[int] = None
        self.current_reply = ""
        self.best_reply_quality = 0.0
        self.cumulative_reward = 0.0
        self.last_reward = RewardModel()
        self.reward_history: List[float] = []
        self.actions_taken: List[Dict[str, Any]] = []
        self.decision_log: List[str] = ["Episode reset"]
        self.seen_action_signatures: set[str] = set()
        self.reward_flags = {"intent": False, "priority": False}
        return self._observation()

    def step(self, action: Any) -> Tuple[SupportObservation, float, bool, Dict[str, Any]]:
        """Apply an action and return observation, scalar reward, done flag, and info."""
        if self.done:
            reward_model = self._bounded_reward(raw_reward=-0.1, breakdown={"invalid_action": -0.1})
            self.reward_history.append(reward_model.value)
            self.last_reward = reward_model
            info: Dict[str, Any] = {"task_id": self.task_id, "error": "Episode already completed"}
            info["reward_model"] = reward_model.model_dump()
            return self._observation(), reward_model.value, self.done, info

        self.step_count += 1
        info: Dict[str, Any] = {"task_id": self.task_id}

        action_model, validation_error = self._coerce_action(action)
        if validation_error is not None or action_model is None:
            self.decision_log.append(f"Invalid action rejected: {validation_error}")
            self.actions_taken.append({"kind": "invalid", "error": validation_error, "step": self.step_count})
            raw_reward = -0.1
            breakdown = {"invalid_action": -0.1}
            if self.step_count >= self.max_steps:
                raw_reward -= 0.3
                breakdown["step_limit_penalty"] = -0.3
                self.done = True
                info["termination_reason"] = "step_limit"
            reward_model = self._bounded_reward(raw_reward=raw_reward, breakdown=breakdown)
            self.reward_history.append(reward_model.value)
            self.last_reward = reward_model
            info["error"] = validation_error
            info["reward_model"] = reward_model.model_dump()
            info["task_score"] = self.current_task.grader(self._agent_outputs())
            return self._observation(), reward_model.value, self.done, info

        canonical = action_model.canonical()
        repeated = canonical in self.seen_action_signatures
        raw_reward = 0.0
        breakdown: Dict[str, float] = {}

        if repeated:
            raw_reward -= 0.2
            breakdown["repeat_action"] = -0.2
            self.decision_log.append(f"Repeated action detected: {action_model.render()}")

        if action_model.kind == "classify_intent":
            self.current_intent = action_model.intent
            self.decision_log.append(f"Intent classified as {action_model.intent}")
            if action_model.intent == self.current_task.intent and not self.reward_flags["intent"]:
                raw_reward += 0.2
                breakdown["intent_match"] = 0.2
                self.reward_flags["intent"] = True
        elif action_model.kind == "set_priority":
            self.current_priority = action_model.priority
            self.decision_log.append(f"Priority set to {action_model.priority}")
            if action_model.priority == self.current_task.priority and not self.reward_flags["priority"]:
                raw_reward += 0.2
                breakdown["priority_match"] = 0.2
                self.reward_flags["priority"] = True
        elif action_model.kind == "draft_reply":
            self.current_reply = (action_model.text or "").strip()
            self.decision_log.append("Reply drafted")
            quality = self.current_task.reply_quality(self.current_reply)
            delta = round(max(0.0, quality - self.best_reply_quality), 4)
            if delta > 0:
                raw_reward += delta
                breakdown["reply_quality"] = delta
                self.best_reply_quality = quality
        elif action_model.kind == "submit":
            self.decision_log.append("Episode submitted")
            if self._has_all_required_actions():
                raw_reward += 0.1
                breakdown["submit_bonus"] = 0.1
            self.done = True

        self.seen_action_signatures.add(canonical)
        action_record = action_model.model_dump(exclude_none=True)
        action_record["step"] = self.step_count
        self.actions_taken.append(action_record)

        if not self.done and self.step_count >= self.max_steps:
            raw_reward -= 0.3
            breakdown["step_limit_penalty"] = -0.3
            self.done = True
            info["termination_reason"] = "step_limit"
        elif self.done:
            info["termination_reason"] = "submit"

        reward_model = self._bounded_reward(raw_reward=raw_reward, breakdown=breakdown)
        self.reward_history.append(reward_model.value)
        self.last_reward = reward_model
        info["reward_model"] = reward_model.model_dump()
        info["task_score"] = self.current_task.grader(self._agent_outputs())
        return self._observation(), reward_model.value, self.done, info

    def state(self) -> Dict[str, Any]:
        """Return the current internal state as a serialisable dictionary."""
        return {
            "task_id": self.task_id,
            "task": {
                "title": self.current_task.title,
                "description": self.current_task.description,
                "difficulty": self.current_task.difficulty,
            },
            "step_count": self.step_count,
            "max_steps": self.max_steps,
            "done": self.done,
            "current_intent": self.current_intent,
            "current_priority": self.current_priority,
            "current_reply": self.current_reply,
            "best_reply_quality": self.best_reply_quality,
            "actions_taken": self.actions_taken,
            "decision_log": self.decision_log,
            "reward_history": self.reward_history,
            "last_reward": self.last_reward.model_dump(),
            "cumulative_reward": self.cumulative_reward,
        }

    def _coerce_action(self, action: Any) -> Tuple[Optional[SupportAction], Optional[str]]:
        if isinstance(action, SupportAction):
            return action, None
        try:
            return SupportAction.model_validate(action), None
        except ValidationError as exc:
            first_error = exc.errors()[0]
            return None, str(first_error.get("msg", "invalid action"))

    def _has_all_required_actions(self) -> bool:
        return bool(self.current_intent and self.current_priority and self.current_reply.strip())

    def _bounded_reward(self, raw_reward: float, breakdown: Dict[str, float]) -> RewardModel:
        """Keep cumulative reward inside [0.0, 1.0] while preserving dense signals."""
        bounded = raw_reward
        if raw_reward > 0:
            bounded = min(raw_reward, 1.0 - self.cumulative_reward)
        elif raw_reward < 0:
            bounded = max(raw_reward, -self.cumulative_reward)

        self.cumulative_reward = round(self.cumulative_reward + bounded, 4)
        return RewardModel(
            value=round(bounded, 4),
            raw_value=round(raw_reward, 4),
            cumulative=self.cumulative_reward,
            breakdown={key: round(value, 4) for key, value in breakdown.items()},
        )

    def _observation(self) -> SupportObservation:
        return SupportObservation(
            task_id=self.task_id,
            difficulty=self.current_task.difficulty,
            ticket_title=self.current_task.title,
            ticket_description=self.current_task.description,
            previous_actions=[self._format_record(record) for record in self.actions_taken],
            decision_log=self.decision_log[-5:],
            reward_history=self.reward_history[-5:],
            steps_taken=self.step_count,
            steps_remaining=max(self.max_steps - self.step_count, 0),
            done=self.done,
        )

    def _format_record(self, record: Dict[str, Any]) -> str:
        kind = record.get("kind")
        if kind == "classify_intent":
            return f"classify_intent({record.get('intent')})"
        if kind == "set_priority":
            return f"set_priority({record.get('priority')})"
        if kind == "draft_reply":
            return f"draft_reply({record.get('text', '')})"
        if kind == "submit":
            return "submit()"
        return f"invalid({record.get('error', 'unknown')})"

    def _agent_outputs(self) -> Dict[str, Any]:
        return {
            "intent": self.current_intent,
            "priority": self.current_priority,
            "reply": self.current_reply,
            "submitted": self.done and any(action.get("kind") == "submit" for action in self.actions_taken),
            "actions": self.actions_taken,
        }
