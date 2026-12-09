"""Permanent single-session interview deletion with two-phase retryable cleanup.

Phases:
  A. Atomically fence & claim the session into ``status="deleting"`` so no new
     answers, code submissions, report finalization, checkpoints, or outbox/TG
     events can be written for it. Active in-flight operations return HTTP 409.
  B. Execute idempotent external cleanups (LangGraph checkpoints, Redis/file
     session snapshots, create/engine/guard/tag-mismatch logs, Trace Graph
     per-session contributions). If ANY external cleanup fails, release the
     short delete lock while KEEPING ``status="deleting"`` and return HTTP 503
     so the user can safely retry without losing tracking metadata.
  C. Inside ONE atomic DB transaction, scrub cross-session references in OTHER
     sessions/reports and delete all session-owned DB rows in FK-safe order.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
import time
from typing import Any, Callable

from fastapi import HTTPException, status
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from app.models import (
    Answer,
    CodeSubmission,
    InterviewOperation,
    InterviewOutboxEvent,
    InterviewSession,
    LLMUsage,
    Question,
    ScoreReport,
    TagMismatchReview,
)
from app.observability.node_trace import delete_session_trace
from app.services.create_timing_log import delete_create_trace
from app.services.creation_recovery import fail_creation
from app.services.interview_graph.checkpointer import delete_session_checkpoints
from app.services.session_checkpoint import delete_checkpoint
from app.services.session_guard_log import delete_guard_log
from app.services.tag_mismatch_queue import purge_session_tag_mismatch_logs
from app.services.tg_graph import TraceGraphStore

logger = logging.getLogger(__name__)

DELETING_OPERATION_MARKER = "__deleting__"
DELETE_LOCK_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class DeleteCleanupHooks:
    """Optional overrides for isolated tests and fault-injection verification."""

    delete_checkpoints: Callable[[int, list[str]], dict[str, Any]] | None = None
    delete_session_snapshot: Callable[[int], dict[str, Any]] | None = None
    delete_session_files: Callable[[int], dict[str, Any]] | None = None
    purge_trace_graph: Callable[[int, list[str]], dict[str, Any]] | None = None


def _validate_session_id(session_id: int) -> int:
    sid = int(session_id)
    if sid <= 0:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="面试会话不存在")
    return sid


def _delete_session_files(session_id: int) -> dict[str, Any]:
    return {
        "create_trace_deleted": delete_create_trace(session_id),
        "guard_log_deleted": delete_guard_log(session_id),
        "engine_trace_deleted": delete_session_trace(session_id),
        "tag_mismatch_log_lines_removed": purge_session_tag_mismatch_logs(session_id),
    }


def _strip_provenance_from_items(items: list[Any], target_sid: int) -> tuple[bool, int]:
    """Strip weakness_provenance referencing target_sid from a list of plan/report items."""
    changed = False
    removed = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        wp = item.get("weakness_provenance")
        if isinstance(wp, dict):
            raw_src = wp.get("source_session_id")
            try:
                src_int = int(raw_src) if raw_src is not None else None
            except (TypeError, ValueError):
                src_int = None
            if src_int == target_sid:
                item.pop("weakness_provenance", None)
                changed = True
                removed += 1
        turns = item.get("turns")
        if isinstance(turns, list):
            t_changed, t_removed = _strip_provenance_from_items(turns, target_sid)
            if t_changed:
                changed = True
                removed += t_removed
    return changed, removed


def _strip_inline_session_ref_text(text: str, target_sid: int) -> tuple[str, bool]:
    pattern = re.compile(rf"【历史薄弱点复练来源】[^\n]*#{target_sid}\b[^\n]*\n?")
    cleaned, count = pattern.subn("", text)
    return cleaned.strip() if count else text, count > 0


def _scrub_cross_session_references(db: Session, *, user_id: int, deleted_session_id: int) -> dict[str, int]:
    """Remove links and copied evidence pointing to deleted_session_id in OTHER sessions/reports."""
    parent_links_cleared = 0
    sessions_scrubbed = 0
    plan_refs_removed = 0
    reports_scrubbed = 0
    report_refs_removed = 0

    parent_res = db.execute(
        update(InterviewSession)
        .where(
            InterviewSession.parent_session_id == deleted_session_id,
            InterviewSession.id != deleted_session_id,
        )
        .values(parent_session_id=None)
        .execution_options(synchronize_session=False)
    )
    parent_links_cleared = int(parent_res.rowcount or 0)

    other_sessions = list(
        db.scalars(
            select(InterviewSession).where(
                InterviewSession.user_id == user_id,
                InterviewSession.id != deleted_session_id,
            )
        ).all()
    )
    sid_token = str(deleted_session_id)
    other_session_ids: list[int] = []
    for other in other_sessions:
        other_session_ids.append(other.id)
        session_modified = False
        if other.state_json and sid_token in other.state_json and "weakness_provenance" in other.state_json:
            try:
                state_obj = json.loads(other.state_json)
            except json.JSONDecodeError:
                state_obj = None
            if isinstance(state_obj, dict):
                plan = state_obj.get("plan")
                if isinstance(plan, list):
                    ch, cnt = _strip_provenance_from_items(plan, deleted_session_id)
                    if ch:
                        session_modified = True
                        plan_refs_removed += cnt
                        other.state_json = json.dumps(state_obj, ensure_ascii=False)
                        if other.plan_json:
                            other.plan_json = json.dumps(plan, ensure_ascii=False)
                per_q = state_obj.get("per_question")
                if isinstance(per_q, dict):
                    ch2, cnt2 = _strip_provenance_from_items(list(per_q.values()), deleted_session_id)
                    if ch2:
                        session_modified = True
                        plan_refs_removed += cnt2
                        other.state_json = json.dumps(state_obj, ensure_ascii=False)
        elif other.plan_json and sid_token in other.plan_json and "weakness_provenance" in other.plan_json:
            try:
                plan_obj = json.loads(other.plan_json)
            except json.JSONDecodeError:
                plan_obj = None
            if isinstance(plan_obj, list):
                ch, cnt = _strip_provenance_from_items(plan_obj, deleted_session_id)
                if ch:
                    session_modified = True
                    plan_refs_removed += cnt
                    other.plan_json = json.dumps(plan_obj, ensure_ascii=False)
        if session_modified:
            sessions_scrubbed += 1

    if other_session_ids:
        other_reports = list(
            db.scalars(
                select(ScoreReport).where(ScoreReport.session_id.in_(other_session_ids))
            ).all()
        )
        for rep in other_reports:
            if not rep.report_json or sid_token not in rep.report_json:
                continue
            try:
                rep_obj = json.loads(rep.report_json)
            except json.JSONDecodeError:
                continue
            if not isinstance(rep_obj, dict):
                continue
            rep_modified = False
            per_q = rep_obj.get("per_question")
            if isinstance(per_q, list):
                ch, cnt = _strip_provenance_from_items(per_q, deleted_session_id)
                if ch:
                    rep_modified = True
                    report_refs_removed += cnt
                for q_item in per_q:
                    if not isinstance(q_item, dict):
                        continue
                    for field in ("comment", "summary", "feedback"):
                        val = q_item.get(field)
                        if isinstance(val, str) and f"#{deleted_session_id}" in val:
                            cleaned, did = _strip_inline_session_ref_text(val, deleted_session_id)
                            if did:
                                q_item[field] = cleaned
                                rep_modified = True
            if rep_modified:
                rep.report_json = json.dumps(rep_obj, ensure_ascii=False)
                reports_scrubbed += 1

    return {
        "parent_links_cleared": parent_links_cleared,
        "other_sessions_scrubbed": sessions_scrubbed,
        "plan_weakness_refs_removed": plan_refs_removed,
        "other_reports_scrubbed": reports_scrubbed,
        "report_weakness_refs_removed": report_refs_removed,
    }


def _claim_deleting_state(db: Session, *, session_id: int, user_id: int) -> None:
    """Phase A: verify ownership, reject active in-flight work, and atomically mark deleting."""
    session = db.get(InterviewSession, session_id, populate_existing=True)
    if session is None or session.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="面试会话不存在")

    now = time.time()

    # Reclaim expired creation first so timed-out creating records follow standard refund rules.
    if session.status == "creating" and session.creation_deadline and session.creation_deadline <= now:
        fail_creation(db, session_id, expired_only=True)
        session = db.get(InterviewSession, session_id, populate_existing=True)
        if session is None or session.user_id != user_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="面试会话不存在")

    # Reclaim expired normal operation locks so abandoned locks do not block deletion forever.
    if (
        session.status != "deleting"
        and session.pending_operation
        and (session.operation_deadline or 0) <= now
    ):
        old_op = session.pending_operation
        released = db.execute(
            update(InterviewSession)
            .where(
                InterviewSession.id == session_id,
                InterviewSession.pending_operation == old_op,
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
                    InterviewOperation.request_id == old_op,
                    InterviewOperation.status == "processing",
                )
                .values(status="expired", updated_at=now)
                .execution_options(synchronize_session=False)
            )
        db.commit()
        session = db.get(InterviewSession, session_id, populate_existing=True)
        if session is None or session.user_id != user_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="面试会话不存在")

    if session.status == "creating":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="该场面试正在规划生成中，请稍候完成后再删除",
        )

    if session.status == "deleting":
        if session.pending_operation == DELETING_OPERATION_MARKER and (session.operation_deadline or 0) > now:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="该场面试正在删除清理中，请稍候刷新",
            )
        reclaimed = db.execute(
            update(InterviewSession)
            .where(
                InterviewSession.id == session_id,
                InterviewSession.user_id == user_id,
                InterviewSession.status == "deleting",
                InterviewSession.version == session.version,
            )
            .values(
                pending_operation=DELETING_OPERATION_MARKER,
                operation_deadline=now + DELETE_LOCK_TIMEOUT_SECONDS,
                version=InterviewSession.version + 1,
            )
            .execution_options(synchronize_session=False)
        )
        if reclaimed.rowcount != 1:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="该场面试正在删除清理中，请稍候刷新",
            )
        db.execute(
            update(InterviewOutboxEvent)
            .where(
                InterviewOutboxEvent.session_id == session_id,
                InterviewOutboxEvent.status == "pending",
            )
            .values(status="cancelled")
            .execution_options(synchronize_session=False)
        )
        db.commit()
        return

    if session.pending_operation:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="该场面试正在处理提交或生成报告中，请稍候完成后再删除",
        )

    claimed = db.execute(
        update(InterviewSession)
        .where(
            InterviewSession.id == session_id,
            InterviewSession.user_id == user_id,
            InterviewSession.version == session.version,
            InterviewSession.status != "creating",
            InterviewSession.status != "deleting",
            InterviewSession.pending_operation.is_(None),
        )
        .values(
            status="deleting",
            pending_operation=DELETING_OPERATION_MARKER,
            operation_deadline=now + DELETE_LOCK_TIMEOUT_SECONDS,
            version=InterviewSession.version + 1,
        )
        .execution_options(synchronize_session=False)
    )
    if claimed.rowcount != 1:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="该场面试状态已变化或正在处理中，请刷新后重试",
        )

    # Immediately cancel pending outbox events & any stale processing operations.
    db.execute(
        update(InterviewOutboxEvent)
        .where(
            InterviewOutboxEvent.session_id == session_id,
            InterviewOutboxEvent.status == "pending",
        )
        .values(status="cancelled")
        .execution_options(synchronize_session=False)
    )
    db.execute(
        update(InterviewOperation)
        .where(
            InterviewOperation.session_id == session_id,
            InterviewOperation.status == "processing",
        )
        .values(status="cancelled", updated_at=now)
        .execution_options(synchronize_session=False)
    )
    db.commit()


def _release_delete_lock_keep_deleting(db: Session, *, session_id: int) -> None:
    """On partial external cleanup failure, release active lock while retaining status='deleting'."""
    try:
        db.rollback()
        db.execute(
            update(InterviewSession)
            .where(
                InterviewSession.id == session_id,
                InterviewSession.status == "deleting",
                InterviewSession.pending_operation == DELETING_OPERATION_MARKER,
            )
            .values(
                pending_operation=None,
                operation_deadline=None,
                version=InterviewSession.version + 1,
            )
            .execution_options(synchronize_session=False)
        )
        db.commit()
    except Exception:  # noqa: BLE001
        db.rollback()
        logger.exception("failed to release delete lock session_id=%s", session_id)


def permanently_delete_session(
    db: Session,
    *,
    session_id: int,
    user_id: int,
    hooks: DeleteCleanupHooks | None = None,
) -> dict[str, Any]:
    """Permanently delete a single owned interview session and all attributable artifacts."""
    sid = _validate_session_id(session_id)
    h = hooks or DeleteCleanupHooks()

    # Phase A: Fence & claim into durable status='deleting'.
    _claim_deleting_state(db, session_id=sid, user_id=user_id)

    # Collect known thread_ids & outbox event_ids while DB rows are still intact (survives retry).
    known_thread_ids = sorted(
        {
            str(tid).strip()
            for tid in db.scalars(
                select(InterviewOperation.thread_id).where(
                    InterviewOperation.session_id == sid,
                    InterviewOperation.thread_id.is_not(None),
                )
            ).all()
            if str(tid or "").strip()
        }
    )
    known_event_ids = sorted(
        {
            str(eid).strip()
            for eid in db.scalars(
                select(InterviewOutboxEvent.event_id).where(
                    InterviewOutboxEvent.session_id == sid,
                )
            ).all()
            if str(eid or "").strip()
        }
    )

    # Phase B: Idempotent external cleanups (checkpoints, cache/files, Trace Graph).
    # Run all steps so partial progress is captured, but NEVER mark success if any step fails!
    failures: list[tuple[str, str]] = []
    checkpoint_summary: dict[str, Any] = {}
    snapshot_summary: dict[str, Any] = {}
    files_summary: dict[str, Any] = {}
    tg_summary: dict[str, Any] = {}

    try:
        fn = h.delete_checkpoints or delete_session_checkpoints
        checkpoint_summary = fn(sid, known_thread_ids)
    except Exception as exc:  # noqa: BLE001
        logger.exception("checkpoint cleanup failed session_id=%s", sid)
        failures.append(("检查点清理", str(exc)))

    try:
        fn = h.delete_session_snapshot or delete_checkpoint
        snapshot_summary = fn(sid)
    except Exception as exc:  # noqa: BLE001
        logger.exception("session snapshot cleanup failed session_id=%s", sid)
        failures.append(("会话缓存清理", str(exc)))

    try:
        fn = h.delete_session_files or _delete_session_files
        files_summary = fn(sid)
    except Exception as exc:  # noqa: BLE001
        logger.exception("session file cleanup failed session_id=%s", sid)
        failures.append(("日志文件清理", str(exc)))

    try:
        if h.purge_trace_graph is not None:
            tg_summary = h.purge_trace_graph(sid, known_event_ids)
        else:
            tg_summary = TraceGraphStore().purge_session(sid, event_ids=known_event_ids)
    except Exception as exc:  # noqa: BLE001
        logger.exception("trace graph cleanup failed session_id=%s", sid)
        failures.append(("追问图谱清理", str(exc)))

    if failures:
        _release_delete_lock_keep_deleting(db, session_id=sid)
        failed_names = "、".join(name for name, _ in failures)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"删除清理未完成（{failed_names}失败），该记录已保留为「正在删除」，请稍后重试以彻底清理",
        )

    # Phase C: Final atomic DB transaction (cross-session scrub + FK-safe row deletion).
    try:
        cross_refs = _scrub_cross_session_references(
            db, user_id=user_id, deleted_session_id=sid
        )
        answers_deleted = int(
            db.execute(delete(Answer).where(Answer.session_id == sid)).rowcount or 0
        )
        code_subs_deleted = int(
            db.execute(delete(CodeSubmission).where(CodeSubmission.session_id == sid)).rowcount or 0
        )
        questions_deleted = int(
            db.execute(delete(Question).where(Question.session_id == sid)).rowcount or 0
        )
        reports_deleted = int(
            db.execute(delete(ScoreReport).where(ScoreReport.session_id == sid)).rowcount or 0
        )
        ops_deleted = int(
            db.execute(delete(InterviewOperation).where(InterviewOperation.session_id == sid)).rowcount or 0
        )
        outbox_deleted = int(
            db.execute(delete(InterviewOutboxEvent).where(InterviewOutboxEvent.session_id == sid)).rowcount or 0
        )
        llm_usages_deleted = int(
            db.execute(delete(LLMUsage).where(LLMUsage.session_id == sid)).rowcount or 0
        )
        tag_mismatches_deleted = int(
            db.execute(delete(TagMismatchReview).where(TagMismatchReview.session_id == sid)).rowcount or 0
        )
        session_deleted = int(
            db.execute(
                delete(InterviewSession).where(
                    InterviewSession.id == sid,
                    InterviewSession.user_id == user_id,
                    InterviewSession.status == "deleting",
                )
            ).rowcount
            or 0
        )
        if session_deleted != 1:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="会话删除状态异常，请刷新列表确认",
            )
        db.commit()
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        _release_delete_lock_keep_deleting(db, session_id=sid)
        logger.exception("final DB deletion failed session_id=%s", sid)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="数据库删除失败，该记录已保留为「正在删除」，请稍后重试",
        ) from exc

    logger.info(
        "session_permanently_deleted session_id=%s user_id=%s answers=%d questions=%d reports=%d checkpoints=%d",
        sid,
        user_id,
        answers_deleted,
        questions_deleted,
        reports_deleted,
        int(checkpoint_summary.get("count", 0)),
    )
    return {
        "deleted": True,
        "session_id": sid,
        "status": "deleted",
        "cleaned": {
            "db_rows": {
                "interview_sessions": session_deleted,
                "questions": questions_deleted,
                "answers": answers_deleted,
                "code_submissions": code_subs_deleted,
                "score_reports": reports_deleted,
                "interview_operations": ops_deleted,
                "interview_outbox_events": outbox_deleted,
                "llm_usages": llm_usages_deleted,
                "tag_mismatch_reviews": tag_mismatches_deleted,
            },
            "cross_session_refs": cross_refs,
            "checkpoints": checkpoint_summary,
            "snapshot_cache": snapshot_summary,
            "files": files_summary,
            "trace_graph": tg_summary,
        },
    }
