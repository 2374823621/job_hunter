"""Per-invocation runtime context injection for LangGraph nodes.

Keeps non-serializable or heavy resources (LLM clients, API keys, InterviewEngine,
full InterviewState, resume_raw, retrieved materials, stream callbacks, test fault hooks)
OUT of LangGraph checkpoints so checkpoints remain tiny, fast, and free of secrets.
"""
from __future__ import annotations

import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from app.schemas.interview import InterviewState
from app.services.interviewer_engine import InterviewEngine


@dataclass
class GraphRuntimeContext:
    """Ephemeral dependencies bound to one graph invocation via configurable['run_token']."""

    session_id: int
    engine: InterviewEngine
    base_state: InterviewState | None = None
    on_token: Callable[[str], None] | None = None
    judge_fn: Callable[..., dict] | None = None
    fault_hook: Callable[[str], None] | None = None
    claim_guard: Callable[[], None] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


_registry_lock = threading.RLock()
_registry: dict[str, GraphRuntimeContext] = {}


@contextmanager
def bind_runtime_context(ctx: GraphRuntimeContext) -> Iterator[str]:
    """Register a runtime context for the duration of a single graph invocation."""
    token = uuid.uuid4().hex
    with _registry_lock:
        _registry[token] = ctx
    try:
        yield token
    finally:
        with _registry_lock:
            _registry.pop(token, None)


def peek_runtime_context(config: dict[str, Any] | None) -> GraphRuntimeContext | None:
    configurable = (config or {}).get("configurable") or {}
    token = configurable.get("run_token")
    if not token:
        return None
    with _registry_lock:
        return _registry.get(token)


def get_runtime_context(config: dict[str, Any] | None) -> GraphRuntimeContext:
    ctx = peek_runtime_context(config)
    if ctx is None:
        configurable = (config or {}).get("configurable") or {}
        if not configurable.get("run_token"):
            raise RuntimeError("Missing run_token in LangGraph RunnableConfig")
        raise RuntimeError("GraphRuntimeContext expired or not bound for this invocation")
    return ctx


def assert_claim_active(ctx: GraphRuntimeContext | None) -> None:
    if ctx is not None and ctx.claim_guard is not None:
        ctx.claim_guard()


def maybe_inject_fault(ctx: GraphRuntimeContext, point: str) -> None:
    if ctx.fault_hook is not None:
        ctx.fault_hook(point)
