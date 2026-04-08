"""FastAPI wrapper for the support ticket triage environment."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import FastAPI

from env import SupportTicketTriageEnv
from models import ResetRequest, SupportAction


app = FastAPI(title="Support Ticket Triage OpenEnv", version="0.1.0")
ENV = SupportTicketTriageEnv()


@app.get("/health")
def health() -> Dict[str, str]:
    """Simple liveness probe."""
    return {"status": "ok"}


@app.post("/reset")
def reset(payload: ResetRequest | None = None) -> Dict[str, Any]:
    """Reset the environment, optionally switching tasks."""
    observation = ENV.reset(task_id=payload.task_id if payload else None)
    return observation.model_dump()


@app.post("/step")
def step(action: SupportAction) -> Dict[str, Any]:
    """Apply one action to the environment."""
    observation, reward, done, info = ENV.step(action)
    return {
        "observation": observation.model_dump(),
        "reward": reward,
        "done": done,
        "info": info,
    }


@app.get("/state")
def state() -> Dict[str, Any]:
    """Expose the full serialisable environment state."""
    return ENV.state()
