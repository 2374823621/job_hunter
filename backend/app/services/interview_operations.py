"""Short-transaction command claims, reclaimable LangGraph execution fencing, and transactional outbox.

PostgreSQL is the sole authority for user-visible interview progress and reports.
LangGraph checkpoints recover in-flight computation of an operation under a stable thread_id.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from fastapi import HTTPException
from sqlalchemy import select, update
from sqlalchemy.orm import Session
from sqlalchemy.orm.exc import StaleDataError

from app.config import settings
from app.models import InterviewOperation, InterviewOutboxEvent, InterviewSession

logger = logging.getLogger(__name__)

OPERATION_TIMEOUT_SECONDS = 2 * 60
OPERATION_HEARTBEAT_INTERVAL_SECONDS = 30
OPERATION_MAX_LEASE_SECONDS = 6 * 60


def _start_lease_heartbeat(
    bind: Any,
    *,
    op_id: int,
    claim_version: int,
    session_id: int,
    request_id: str,
) -> tuple[threading.Event, threading.Thread | None]:
    """While an operation worker thread is alive, periodically renew its DB lease up to a hard cap.

    If the worker crashes or the container restarts, the heartbeat stops and the lease expires
    normally after OPERATION_TIMEOUT_SECONDS so another request can safely reclaim & recover.
    """
    stop_event = threading.Event()
    if bind is None:
        return stop_event, None
    started_at = time.time()

    def _beat() -> None:
        while not stop_event.wait(OPERATION_HEARTBEAT_INTERVAL_SECONDS):
            now = time.time()
            if now - started_at >= OPERATION_MAX_LEASE_SECONDS:
                logger.warning(
                    "operation lease reached max cap (%ss) op_id=%s session_id=%s",
                    OPERATION_MAX_LEASE_SECONDS,
                    op_id,
                    session_id,
                )
                return
            try:
                with bind.begin() as conn:
                    renewed = conn.execute(
                        update(InterviewOperation)
                        .where(
                            InterviewOperation.id == op_id,
                            InterviewOperation.claim_version == claim_version,
                            InterviewOperation.status == "processing",
                        )
                        .values(updated_at=now)
                    )
                    if renewed.rowcount != 1:
                        return
                    conn.execute(
                        update(InterviewSession)
                        .where(
                            InterviewSession.id == session_id,
                            InterviewSession.pending_operation == request_id,
                            InterviewSession.status == "active",
                        )
                        .values(operation_deadline=now + OPERATION_TIMEOUT_SECONDS)
                    )
            except Exception:  # noqa: BLE001
                logger.debug("operation lease heartbeat failed op_id=%s", op_id, exc_info=True)

    t = threading.Thread(target=_beat, daemon=True, name=f"op-lease-{op_id}")
    t.start()
    return stop_event, t


@dataclass(frozen=True)
class OperationContext:
    """Metadata passed to operation actions for stable LangGraph checkpointing & fencing."""

    session_id: int
    request_id: str
    kind: str
    thread_id: str
    claim_version: int
    engine_version: str
    graph_version: str
    is_recovery: bool
    progress_guard: dict[str, Any]
    op_id: int | None = None
    claim_guard: Callable[[], None] | None = None


def _build_claim_guard(
    bind: Any,
    op_id: int,
    expected_claim_version: int,
    *,
    session_id: int | None = None,
) -> Callable[[], None]:
    """Create a thread-safe fencing guard that verifies DB claim_version & active session before checkpoint writes."""
    from app.services.interview_graph.checkpointer import StaleClaimError

    def _guard() -> None:
        with bind.connect() as conn:
            row = conn.execute(
                select(InterviewOperation.claim_version, InterviewOperation.status, InterviewOperation.session_id).where(
                    InterviewOperation.id == op_id
                )
            ).first()
            if (
                row is None
                or int(row[0] or 0) != int(expected_claim_version)
                or str(row[1] or "") != "processing"
            ):
                raise StaleClaimError(
                    f"Operation {op_id} lost claim fence (expected={expected_claim_version}, actual={row})"
                )
            sid = session_id if session_id is not None else row[2]
            if sid is not None:
                sess_status = conn.execute(
                    select(InterviewSession.status).where(InterviewSession.id == sid)
                ).scalar()
                if sess_status is None or str(sess_status) != "active":
                    raise StaleClaimError(
                        f"Session {sid} is no longer active (status={sess_status})"
                    )

    return _guard


def _progress_snapshot(session: InterviewSession) -> dict[str, Any]:
    """Extract the business progress guard used to verify safe takeover on retry."""
    stage = str(session.stages or "")
    cursor = int(session.current_q_index or 0)
    rounds_used = int(session.rounds_used or 0)
    if session.state_json:
        try:
            st = json.loads(session.state_json)
            stage = str(st.get("stage") or stage)
            cursor = int(st.get("cursor", cursor))
            rounds_used = int(st.get("rounds_used", rounds_used))
        except Exception:  # noqa: BLE001
            pass
    return {
        "stage": stage,
        "cursor": cursor,
        "rounds_used": rounds_used,
    }


def _resolve_engine_version(session: InterviewSession) -> tuple[str, str]:
    gv = str(getattr(session, "graph_version", "") or "").strip() or settings.interview_graph_version
    return "langgraph", gv


def release_orphan_operations(db: Session) -> int:
    """进程启动时回收所有残留操作锁。"""
    rows = list(
        db.execute(
            select(InterviewSession.id, InterviewSession.pending_operation).where(
                InterviewSession.pending_operation.is_not(None),
            )
        )
    )
    count = 0
    now = time.time()
    for sid, request_id in rows:
        changed = db.execute(
            update(InterviewSession)
            .where(
                InterviewSession.id == sid,
                InterviewSession.pending_operation == request_id,
            )
            .values(
                pending_operation=None,
                operation_deadline=None,
                version=InterviewSession.version + 1,
            )
            .execution_options(synchronize_session=False)
        )
        if changed.rowcount:
            db.execute(
                update(InterviewOperation)
                .where(
                    InterviewOperation.session_id == sid,
                    InterviewOperation.request_id == request_id,
                    InterviewOperation.status == "processing",
                )
                .values(status="expired", updated_at=now)
            )
            count += 1
    if rows:
        db.commit()
    return count


def recover_expired_operations(db: Session) -> int:
    """Release abandoned claims even when no client sends another command."""
    now = time.time()
    expired = list(
        db.execute(
            select(InterviewSession.id, InterviewSession.pending_operation).where(
                InterviewSession.pending_operation.is_not(None),
                InterviewSession.operation_deadline <= now,
            )
        )
    )
    count = 0
    for sid, request_id in expired:
        changed = db.execute(
            update(InterviewSession)
            .where(
                InterviewSession.id == sid,
                InterviewSession.pending_operation == request_id,
                InterviewSession.operation_deadline <= time.time(),
            )
            .values(
                pending_operation=None,
                operation_deadline=None,
                version=InterviewSession.version + 1,
            )
            .execution_options(synchronize_session=False)
        )
        if changed.rowcount:
            db.execute(
                update(InterviewOperation)
                .where(
                    InterviewOperation.session_id == sid,
                    InterviewOperation.request_id == request_id,
                    InterviewOperation.status == "processing",
                )
                .values(status="expired", updated_at=time.time())
            )
            count += 1
    if expired:
        db.commit()
    return count


def enqueue_outbox_event(
    db: Session,
    *,
    event_id: str,
    session_id: int,
    event_type: str,
    payload: dict[str, Any],
) -> bool:
    """Insert an idempotent outbox event inside the active business transaction."""
    for obj in db.new:
        if isinstance(obj, InterviewOutboxEvent) and obj.event_id == event_id:
            return False
    existing = db.scalar(
        select(InterviewOutboxEvent.id).where(InterviewOutboxEvent.event_id == event_id)
    )
    if existing is not None:
        return False
    db.add(
        InterviewOutboxEvent(
            event_id=event_id,
            session_id=session_id,
            event_type=event_type,
            payload_json=json.dumps(payload, ensure_ascii=False),
            status="pending",
            attempts=0,
        )
    )
    return True


def _dispatch_outbox_event(
    event_type: str,
    payload: dict[str, Any],
    *,
    event_id: str | None = None,
) -> None:
    if event_type == "tg_trigger":
        from app.services.tg_graph import TraceGraphStore

        TraceGraphStore().record_trigger(
            str(payload["probe_id"]),
            session_id=payload.get("session_id"),
            previous_probe_id=payload.get("previous_probe_id") or None,
            scene_anchor_ids=payload.get("scene_anchor_ids") or (),
            concept_anchor_ids=payload.get("concept_anchor_ids") or (),
            event_id=event_id,
        )
    elif event_type == "tg_ingest":
        from app.services.tg_graph import TraceGraphStore

        TraceGraphStore().ingest_chain(
            payload.get("chain") or {},
            scene_anchor_ids=payload.get("scene_anchor_ids") or (),
            concept_anchor_ids=payload.get("concept_anchor_ids") or (),
            company_scope=payload.get("company_scope") or None,
            session_id=payload.get("session_id"),
            event_id=event_id,
        )
    else:
        logger.warning("unknown outbox event_type=%s", event_type)


def flush_outbox_events(db: Session, *, session_id: int | None = None, limit: int = 50) -> int:
    """Best-effort idempotent delivery of committed outbox events."""
    stmt = select(InterviewOutboxEvent).where(InterviewOutboxEvent.status == "pending")
    if session_id is not None:
        stmt = stmt.where(InterviewOutboxEvent.session_id == session_id)
    rows = list(db.scalars(stmt.order_by(InterviewOutboxEvent.id.asc()).limit(limit)).all())
    processed = 0
    for row in rows:
        try:
            sess_status = db.scalar(
                select(InterviewSession.status).where(InterviewSession.id == row.session_id)
            )
            if sess_status is None or str(sess_status) == "deleting":
                row.status = "cancelled"
                row.processed_at = datetime.now(timezone.utc)
                db.commit()
                continue
            payload = json.loads(row.payload_json or "{}")
            _dispatch_outbox_event(row.event_type, payload, event_id=row.event_id)
            row.status = "done"
            row.attempts = int(row.attempts or 0) + 1
            row.last_error = None
            row.processed_at = datetime.now(timezone.utc)
            db.commit()
            processed += 1
        except Exception as exc:  # noqa: BLE001
            db.rollback()
            fresh = db.get(InterviewOutboxEvent, row.id)
            if fresh is not None and fresh.status == "pending":
                fresh.attempts = int(fresh.attempts or 0) + 1
                fresh.last_error = str(exc)[:400]
                if fresh.attempts >= 5:
                    fresh.status = "failed"
                db.commit()
            logger.warning("outbox dispatch failed event_id=%s err=%s", row.event_id, exc)
    return processed


def _invoke_action(action: Callable[..., dict], session: InterviewSession, op_ctx: OperationContext) -> dict:
    sig = inspect.signature(action)
    if len(sig.parameters) >= 2:
        return action(session, op_ctx)
    return action(session)


def run_operation(
    db: Session,
    session_id: int,
    user_id: int,
    kind: str,
    payload: dict,
    action: Callable[..., dict],
    *,
    before_commit_hook: Callable[[InterviewSession, OperationContext, dict], None] | None = None,
) -> dict:
    """Claim or reclaim an operation, execute action with stable thread_id, and commit atomically."""
    session = db.get(InterviewSession, session_id, populate_existing=True)
    if session is None or session.user_id != user_id:
        raise HTTPException(404, "面试会话不存在")

    request_id = payload.get("submission_id") or uuid.uuid4().hex
    content = {k: v for k, v in payload.items() if k not in {"submission_id", "expected_version"}}
    fingerprint = hashlib.sha256(
        json.dumps([kind, content], sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()

    now = time.time()
    # Release an expired lock first so a retry on the same submission_id can reclaim cleanly.
    if session.pending_operation and (session.operation_deadline or 0) <= now:
        old_id = session.pending_operation
        released = db.execute(
            update(InterviewSession)
            .where(
                InterviewSession.id == session_id,
                InterviewSession.pending_operation == old_id,
                InterviewSession.operation_deadline <= now,
            )
            .values(
                pending_operation=None,
                operation_deadline=None,
                version=InterviewSession.version + 1,
            )
            .execution_options(synchronize_session=False)
        )
        if released.rowcount:
            db.execute(
                update(InterviewOperation)
                .where(
                    InterviewOperation.session_id == session_id,
                    InterviewOperation.request_id == old_id,
                    InterviewOperation.status == "processing",
                )
                .values(status="expired", updated_at=now)
            )
        db.commit()
        db.refresh(session)
        # If a *different* request hit the expired lock, keep existing 409 refresh semantics.
        if old_id != request_id:
            raise HTTPException(409, "上次处理超时，进度已保留，请刷新后重新提交")

    previous = db.scalar(
        select(InterviewOperation).where(
            InterviewOperation.session_id == session_id,
            InterviewOperation.request_id == request_id,
        )
    )
    if previous is not None:
        if previous.fingerprint != fingerprint:
            raise HTTPException(409, "提交编号已用于其他内容，请刷新后重试")
        if previous.status == "done":
            return json.loads(previous.result_json)
        if previous.status == "processing":
            raise HTTPException(409, "本场正在处理另一项操作，请稍后刷新进度")

    if session.pending_operation:
        raise HTTPException(409, "本场正在处理另一项操作，请稍后刷新进度")
    if session.status != "active":
        raise HTTPException(409, "面试已结束或尚未就绪")

    current_progress = _progress_snapshot(session)
    is_recovery = False
    if previous is not None:
        # Reclaim branch: only allowed when session business progress still matches the
        # original submission's base progress guard.
        try:
            saved_guard = json.loads(previous.progress_guard or "{}")
        except json.JSONDecodeError:
            saved_guard = {}
        if saved_guard and saved_guard != current_progress:
            raise HTTPException(409, "面试进度已推进，上次未完成提交不再重放，请刷新")
        is_recovery = True
    else:
        expected = payload.get("expected_version")
        if expected is not None and expected != session.version:
            raise HTTPException(409, "面试进度已更新，请刷新后再提交")

    # Atomically claim the session lock
    claimed = db.execute(
        update(InterviewSession)
        .where(
            InterviewSession.id == session_id,
            InterviewSession.version == session.version,
            InterviewSession.status == "active",
            InterviewSession.pending_operation.is_(None),
        )
        .values(
            pending_operation=request_id,
            operation_deadline=now + OPERATION_TIMEOUT_SECONDS,
            version=InterviewSession.version + 1,
        )
        .execution_options(synchronize_session=False)
    )
    if claimed.rowcount != 1:
        db.rollback()
        raise HTTPException(409, "面试进度已更新，请刷新后再提交")

    if previous is not None:
        new_claim_version = int(previous.claim_version or 1) + 1
        thread_id = previous.thread_id or f"{kind}:{session_id}:{request_id}"
        locked_engine = previous.engine_version or _resolve_engine_version(session)[0]
        locked_graph = previous.graph_version or _resolve_engine_version(session)[1]
        reclaimed = db.execute(
            update(InterviewOperation)
            .where(
                InterviewOperation.id == previous.id,
                InterviewOperation.claim_version == previous.claim_version,
                InterviewOperation.status.in_(("failed", "expired")),
            )
            .values(
                status="processing",
                claim_version=new_claim_version,
                thread_id=thread_id,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        if reclaimed.rowcount != 1:
            db.rollback()
            raise HTTPException(409, "该提交已被其他请求接管，请刷新进度")
        op_id = previous.id
        claim_version = new_claim_version
    else:
        thread_id = f"{kind}:{session_id}:{request_id}"
        locked_engine, locked_graph = _resolve_engine_version(session)
        claim_version = 1
        operation = InterviewOperation(
            session_id=session_id,
            request_id=request_id,
            kind=kind,
            fingerprint=fingerprint,
            status="processing",
            thread_id=thread_id,
            claim_version=claim_version,
            progress_guard=json.dumps(current_progress, ensure_ascii=False),
            engine_version=locked_engine,
            graph_version=locked_graph,
            updated_at=now,
        )
        db.add(operation)
        db.flush()
        op_id = operation.id

    db.commit()
    db.refresh(session)
    claim_guard = _build_claim_guard(db.get_bind(), op_id, claim_version, session_id=session_id)
    op_ctx = OperationContext(
        session_id=session_id,
        request_id=request_id,
        kind=kind,
        thread_id=thread_id,
        claim_version=claim_version,
        engine_version=locked_engine,
        graph_version=locked_graph,
        is_recovery=is_recovery,
        progress_guard=current_progress,
        op_id=op_id,
        claim_guard=claim_guard,
    )

    heartbeat_stop, _heartbeat_thread = _start_lease_heartbeat(
        db.get_bind(),
        op_id=op_id,
        claim_version=claim_version,
        session_id=session_id,
        request_id=request_id,
    )
    try:
        result = _invoke_action(action, session, op_ctx)
        if before_commit_hook is not None:
            before_commit_hook(session, op_ctx, result)

        # Fence stale workers: verify we STILL hold both the session lock and operation claim_version!
        still_owns_op = db.execute(
            update(InterviewOperation)
            .where(
                InterviewOperation.id == op_id,
                InterviewOperation.claim_version == claim_version,
                InterviewOperation.status == "processing",
            )
            .values(
                status="done",
                result_json=json.dumps(result, ensure_ascii=False),
                updated_at=time.time(),
            )
            .execution_options(synchronize_session=False)
        )
        if still_owns_op.rowcount != 1:
            db.rollback()
            raise HTTPException(409, "本操作已被接管或过期，旧结果未覆盖新进度，请刷新")

        # Verify session lock still belongs to us and session is not deleting before committing
        live_row = db.execute(
            select(InterviewSession.pending_operation, InterviewSession.status).where(
                InterviewSession.id == session_id
            )
        ).first()
        if live_row is None or live_row[0] != request_id or str(live_row[1] or "") == "deleting":
            db.rollback()
            raise HTTPException(409, "会话处理权已变更或正在删除，旧结果未覆盖新进度，请刷新")

        session.pending_operation = None
        session.operation_deadline = None
        session.last_submission_id = request_id
        db.commit()  # State, answers, report, outbox events, and acknowledgement commit atomically.

        # Post-commit best-effort outbox flush (never fails the committed business transaction).
        try:
            flush_outbox_events(db, session_id=session_id)
        except Exception:  # noqa: BLE001
            logger.debug("post-commit outbox flush failed session_id=%s", session_id, exc_info=True)
        return result
    except Exception as exc:
        db.rollback()
        # Only release if THIS worker still owns the claim_version!
        owned = db.execute(
            update(InterviewOperation)
            .where(
                InterviewOperation.id == op_id,
                InterviewOperation.claim_version == claim_version,
                InterviewOperation.status == "processing",
            )
            .values(status="failed", updated_at=time.time())
            .execution_options(synchronize_session=False)
        )
        if owned.rowcount == 1:
            db.execute(
                update(InterviewSession)
                .where(
                    InterviewSession.id == session_id,
                    InterviewSession.pending_operation == request_id,
                )
                .values(
                    pending_operation=None,
                    operation_deadline=None,
                    version=InterviewSession.version + 1,
                )
                .execution_options(synchronize_session=False)
            )
        db.commit()
        from app.services.interview_graph.checkpointer import StaleClaimError

        if isinstance(exc, StaleClaimError):
            raise HTTPException(409, "本操作已被接管或过期，旧结果未覆盖新进度，请刷新") from exc
        if isinstance(exc, StaleDataError):
            raise HTTPException(409, "面试进度已变化，本次结果未覆盖新进度，请刷新") from exc
        raise
    finally:
        heartbeat_stop.set()
