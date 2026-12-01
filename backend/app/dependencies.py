"""FastAPI request dependencies."""

from __future__ import annotations

from fastapi import Request


def get_request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "")
