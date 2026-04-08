"""ASGI entry point expected by OpenEnv multi-mode deployment validation."""

from __future__ import annotations

import uvicorn

from api import app


def main() -> None:
    """Launch the FastAPI app with the expected default host and port."""
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
