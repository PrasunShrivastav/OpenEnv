# Support Ticket Triage OpenEnv

This project implements an OpenEnv-compatible environment for a real customer support workflow: reading an incoming support ticket, classifying intent, assigning urgency, and drafting a compliant short reply. It is designed for RL or agent-evaluation loops where the model needs dense feedback on intermediate decisions, not just a final pass/fail score.

## Why this environment

Customer support triage is a high-volume operational task that directly affects response SLAs, customer satisfaction, and escalation load. This environment models a realistic support-agent loop with hidden ground truth, structured actions, bounded reply requirements, and deterministic graders for repeatable evaluation.

## Environment interface

The core environment lives in [`env.py`](/Users/prasunshrivastav/Desktop/meta/dev/env.py) and exposes:

- `reset(task_id: Optional[str] = None) -> SupportObservation`
- `step(action: SupportAction) -> tuple[SupportObservation, float, bool, dict]`
- `state() -> dict`

### Action space

- `classify_intent(intent: str)` with fixed intents: `billing`, `technical`, `feature request`, `complaint`, `other`
- `set_priority(priority: int)` where priority is `1`, `2`, or `3`
- `draft_reply(text: str)` with a 200-character maximum
- `submit()` to finalise the episode

### Observation space

Each [`SupportObservation`](/Users/prasunshrivastav/Desktop/meta/dev/models.py) includes:

- `ticket_title`
- `ticket_description`
- `previous_actions`
- `decision_log`
- `reward_history`
- `steps_taken`
- `steps_remaining`
- `done`

## Tasks

The task catalog is defined in [`tasks.py`](/Users/prasunshrivastav/Desktop/meta/dev/tasks.py).

- `easy`: billing question, intent `billing`, priority `2`, reply must mention `invoice` or `charge`
- `medium`: vague technical failure, intent `technical`, priority `3`, reply must ask for logs and offer a troubleshooting step
- `hard`: angry repeated-failure complaint, intent `complaint`, priority `3`, reply must apologise, acknowledge impact, offer compensation such as a monthly credit, and avoid dismissive phrasing

Each task ships with a deterministic `grader(agent_outputs) -> float` that scores the final intent, priority, reply quality, and completed submission in `[0.0, 1.0]`.

## Reward design

Dense reward is computed after every step:

- `+0.2` for the first correct `classify_intent`
- `+0.2` for the first correct `set_priority`
- `+0.0` to `+0.4` for improving reply quality
- `+0.1` for `submit()` after all required actions are present
- `-0.1` for invalid actions
- `-0.2` for repeating the exact same action
- `-0.3` when the episode hits the 10-step limit without submitting

The environment bounds cumulative reward to `[0.0, 1.0]`, so penalties reduce earned credit without pushing the episode below zero.

## Files

- [`models.py`](/Users/prasunshrivastav/Desktop/meta/dev/models.py): Pydantic models for actions, observations, and rewards
- [`env.py`](/Users/prasunshrivastav/Desktop/meta/dev/env.py): environment implementation
- [`tasks.py`](/Users/prasunshrivastav/Desktop/meta/dev/tasks.py): task definitions and graders
- [`inference.py`](/Users/prasunshrivastav/Desktop/meta/dev/inference.py): baseline runner with OpenAI-first and heuristic fallback execution
- [`api.py`](/Users/prasunshrivastav/Desktop/meta/dev/api.py): FastAPI wrapper for `/reset`, `/step`, `/state`, `/health`
- [`openenv.yaml`](/Users/prasunshrivastav/Desktop/meta/dev/openenv.yaml): OpenEnv metadata manifest
- [`Dockerfile`](/Users/prasunshrivastav/Desktop/meta/dev/Dockerfile): container image for Hugging Face Spaces
- [`test_env.py`](/Users/prasunshrivastav/Desktop/meta/dev/test_env.py): basic tests

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the baseline

Set environment variables as needed:

```bash
export OPENAI_API_KEY=your_key_here
export MODEL_NAME=gpt-4o-mini
export API_BASE_URL=https://api.openai.com/v1
python inference.py
```

If `OPENAI_API_KEY` is not set, the script falls back to a built-in deterministic baseline so it still runs end to end and preserves the required log format.

Example trailing summary line:

```text
BASELINE_SCORES: easy=0.9 medium=0.9 hard=0.9
```

Baseline scores:

- `easy`: `0.90`
- `medium`: `0.90`
- `hard`: `0.90`

## Run the API locally

```bash
python -m uvicorn api:app --host 0.0.0.0 --port 7860
```

Quick checks:

```bash
curl -s http://127.0.0.1:7860/health
curl -s -X POST http://127.0.0.1:7860/reset -H 'Content-Type: application/json' -d '{"task_id":"easy"}'
```

## Docker and Hugging Face Spaces

Build and run locally:

```bash
docker build -t support-ticket-triage-env .
docker run --rm -p 7860:7860 support-ticket-triage-env
```

The included [`Dockerfile`](/Users/prasunshrivastav/Desktop/meta/dev/Dockerfile) uses `python:3.10-slim`, installs from [`requirements.txt`](/Users/prasunshrivastav/Desktop/meta/dev/requirements.txt), copies the repo, exposes port `7860`, and launches `uvicorn api:app`.

For a Hugging Face Space:

1. Push this repository to a Space-backed repo.
2. Make sure the Space uses Docker runtime.
3. Add `OPENAI_API_KEY` as a secret if you want model-backed baseline runs.
4. Verify `[GET] /health` returns `200`.
5. Verify `[POST] /reset` returns an observation payload.

## Validation

Run the OpenEnv manifest check from the project root:

```bash
openenv validate
```

Run tests:

```bash
pytest -q
```
