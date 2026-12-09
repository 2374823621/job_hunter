"""High-level LangGraph interview orchestration service & PostgreSQL commit adapter.

Applies graph commit bundles to PostgreSQL in ONE atomic transaction alongside
OperationContext claim verification and transactional outbox event registration.
"""
from __future__ import annotations

import copy
import json
import logging
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Answer, CodeSubmission, InterviewSession, Question, ScoreReport
from app.schemas.interview import InterviewState
from app.services.interview_graph.create_graph import run_create_interview_graph
from app.services.interview_graph.turn_graph import run_interview_turn_graph
from app.services.interview_operations import OperationContext, enqueue_outbox_event

logger = logging.getLogger(__name__)


def _apply_commit_to_state(state: InterviewState, commit_payload: dict[str, Any]) -> InterviewState:
    merged = copy.deepcopy(state.to_dict())
    if commit_payload.get("intro_text_update") is not None:
        merged["intro_text"] = commit_payload["intro_text_update"]
    if commit_payload.get("pq_qid") and commit_payload.get("pq_update"):
        merged.setdefault("per_question", {})[commit_payload["pq_qid"]] = copy.deepcopy(
            commit_payload["pq_update"]
        )
    if commit_payload.get("next_pq_qid") and commit_payload.get("next_pq_update"):
        merged.setdefault("per_question", {})[commit_payload["next_pq_qid"]] = copy.deepcopy(
            commit_payload["next_pq_update"]
        )
    if commit_payload.get("history_append"):
        merged.setdefault("history", []).extend(copy.deepcopy(commit_payload["history_append"]))
    merged["cursor"] = int(commit_payload.get("next_cursor", state.cursor))
    merged["stage"] = str(commit_payload.get("next_stage", state.stage))
    merged["rounds_used"] = int(commit_payload.get("next_rounds_used", state.rounds_used))
    if commit_payload.get("plan_patch"):
        patch = commit_payload["plan_patch"]
        p_idx = int(patch.get("index", -1))
        if 0 <= p_idx < len(merged.get("plan") or []) and isinstance(patch.get("question"), dict):
            merged["plan"][p_idx] = copy.deepcopy(patch["question"])
    if commit_payload.get("adaptive_meta_update") is not None:
        merged["adaptive_meta"] = copy.deepcopy(commit_payload["adaptive_meta_update"])
    if commit_payload.get("tool_trace"):
        merged.setdefault("tool_audit", []).extend(copy.deepcopy(commit_payload["tool_trace"]))
    if commit_payload.get("tg_last_probe_id"):
        merged["tg_last_probe_id"] = commit_payload["tg_last_probe_id"]
    if commit_payload.get("tg_last_project"):
        merged["tg_last_project"] = commit_payload["tg_last_project"]
    return InterviewState.from_dict(merged)


def _save_state_to_session(session: InterviewSession, state: InterviewState) -> None:
    session.state_json = json.dumps(state.to_dict(), ensure_ascii=False)
    session.stages = state.stage
    session.current_q_index = state.cursor
    session.rounds_used = state.rounds_used
    session.plan_json = json.dumps(state.plan, ensure_ascii=False)


def _ensure_question_row(
    db: Session,
    session_id: int,
    q_index: int,
    q: dict,
    *,
    question_type: str = "qa",
    flush: bool = True,
) -> Question:
    qrow = db.scalars(
        select(Question).where(Question.session_id == session_id, Question.q_index == q_index)
    ).first()
    rubric = (
        json.dumps({"slug": q.get("slug"), "difficulty": q.get("topic")}, ensure_ascii=False)
        if question_type == "coding"
        else (q.get("rubric") or None)
    )
    if qrow is not None:
        if q.get("text") and qrow.text != q["text"]:
            qrow.text = q["text"]
            qrow.rubric_json = rubric
        return qrow
    qrow = Question(
        session_id=session_id,
        q_index=q_index,
        question_type=question_type,
        text=q["text"],
        rubric_json=rubric,
    )
    db.add(qrow)
    if flush:
        db.flush()
    return qrow


def _persist_report_row(db: Session, session: InterviewSession, report: dict[str, Any]) -> None:
    session.status = "finished"
    session.finished_at = datetime.now(timezone.utc)
    payload = json.dumps(report, ensure_ascii=False, default=str)
    existing = db.scalars(
        select(ScoreReport).where(ScoreReport.session_id == session.id)
    ).first()
    gen_status = str(report.get("generation_status", "unknown"))
    if existing is None:
        db.add(
            ScoreReport(
                session_id=session.id,
                report_json=payload,
                generation_status=gen_status,
            )
        )
    else:
        existing.report_json = payload
        existing.generation_status = gen_status


def execute_create_graph_session(
    *,
    engine: Any,
    session_id: int,
    resume_raw: str,
    profile: dict,
    total_rounds: int,
    mode: str,
    interview_type: str,
    target_role: str = "",
    target_company: str = "",
    job_description: str = "",
    practice_focus: str = "",
    skip_coding: bool = False,
    review_mode: bool = False,
    avoid_topics: list[str] | None = None,
    asked_norms: set[str] | None = None,
    create_op_id: str | None = None,
    graph_version: str | None = None,
    user_id: int | None = None,
    db_bind: Any = None,
    pinned_question_id: str = "",
    pinned_coding_slug: str = "",
    question_bank: list[dict[str, Any]] | None = None,
    fault_hook=None,
) -> tuple[InterviewState, str, list[dict[str, Any]]]:
    thread_id = f"create:{session_id}:{create_op_id or 'init'}"
    return run_create_interview_graph(
        engine=engine,
        thread_id=thread_id,
        session_id=session_id,
        resume_raw=resume_raw,
        profile=profile,
        total_rounds=total_rounds,
        mode=mode,
        interview_type=interview_type,
        target_role=target_role,
        target_company=target_company,
        job_description=job_description,
        practice_focus=practice_focus,
        skip_coding=skip_coding,
        review_mode=review_mode,
        avoid_topics=avoid_topics,
        asked_norms=asked_norms,
        graph_version=graph_version,
        user_id=user_id,
        db_bind=db_bind,
        pinned_question_id=pinned_question_id,
        pinned_coding_slug=pinned_coding_slug,
        question_bank=question_bank,
        fault_hook=fault_hook,
    )


def execute_text_turn_in_tx(
    *,
    session: InterviewSession,
    db: Session,
    state: InterviewState,
    text: str,
    engine: Any,
    op_ctx: OperationContext,
    on_token=None,
    fault_hook=None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run InterviewTurnGraph (text/intro/ask_back) and apply results to DB without committing."""
    from app.observability.trace_context import set_session_id

    set_session_id(session.id)
    commit_payload, _recovered = run_interview_turn_graph(
        engine=engine,
        base_state=state,
        thread_id=op_ctx.thread_id,
        submission_id=op_ctx.request_id,
        command_kind="answer",
        answer_text=text,
        graph_version=op_ctx.graph_version,
        claim_guard=op_ctx.claim_guard,
        on_token=on_token,
        fault_hook=fault_hook,
        extra=extra,
    )

    new_state = _apply_commit_to_state(state, commit_payload)
    before_stage = commit_payload["before_stage"]
    before_cursor = int(commit_payload["before_cursor"])

    if before_stage == "INTRO":
        _ensure_question_row(db, session.id, 0, new_state.plan[0], question_type="qa")
    elif before_stage == "ASKING":
        q = new_state.plan[before_cursor]
        qrow = _ensure_question_row(db, session.id, before_cursor, q, question_type="qa")
        if new_state.cursor == before_cursor:
            qrow.follow_up_count = int(qrow.follow_up_count or 0) + 1
        elif new_state.cursor < len(new_state.plan):
            # Persist the next question row (reflecting any adaptive difficulty swap!) atomically at commit.
            next_q = new_state.plan[new_state.cursor]
            next_type = "coding" if next_q.get("type") == "coding" else "qa"
            _ensure_question_row(db, session.id, new_state.cursor, next_q, question_type=next_type, flush=False)
        pq = new_state.per_question[f"q{before_cursor + 1}"]
        score = pq.get("score")
        db.add(
            Answer(
                session_id=session.id,
                question_id=qrow.id,
                content=text,
                score_json=json.dumps(
                    {k: pq.get(k) for k in ("score", "strengths", "weaknesses")},
                    ensure_ascii=False,
                )
                if score is not None
                else None,
            )
        )

    report = commit_payload.get("final_report")
    if report is not None:
        _persist_report_row(db, session, report)

    for ev in commit_payload.get("outbox_events") or []:
        enqueue_outbox_event(
            db,
            event_id=ev["event_id"],
            session_id=session.id,
            event_type=ev["event_type"],
            payload=ev["payload"],
        )

    _save_state_to_session(session, new_state)
    return {
        "message": commit_payload["interviewer_message"],
        "stage": new_state.stage,
        "status": session.status,
        "finished": session.status == "finished",
        "report": report,
    }


def execute_code_submit_in_tx(
    *,
    session: InterviewSession,
    db: Session,
    state: InterviewState,
    code_payload: dict[str, Any],
    engine: Any,
    op_ctx: OperationContext,
    judge_fn=None,
    fault_hook=None,
) -> dict[str, Any]:
    """Run InterviewTurnGraph (code branch) and apply results to DB without committing."""
    from app.observability.trace_context import set_session_id

    set_session_id(session.id)
    commit_payload, _recovered = run_interview_turn_graph(
        engine=engine,
        base_state=state,
        thread_id=op_ctx.thread_id,
        submission_id=op_ctx.request_id,
        command_kind="code",
        code_payload=code_payload,
        graph_version=op_ctx.graph_version,
        claim_guard=op_ctx.claim_guard,
        judge_fn=judge_fn,
        fault_hook=fault_hook,
    )

    new_state = _apply_commit_to_state(state, commit_payload)
    before_cursor = int(commit_payload["before_cursor"])
    q = new_state.plan[before_cursor]
    qrow = _ensure_question_row(db, session.id, before_cursor, q, question_type="coding")
    judge_res = commit_payload["judge_result"]
    review = commit_payload["code_review"]
    score = float(commit_payload["code_score"])

    db.add(
        Answer(
            session_id=session.id,
            question_id=qrow.id,
            content=f"[算法题提交] 判定：{judge_res['final']}",
            score_json=json.dumps({"score": score}, ensure_ascii=False),
        )
    )
    db.add(
        CodeSubmission(
            session_id=session.id,
            question_id=qrow.id,
            code=code_payload["code"],
            language=f"{code_payload.get('language', 'python')}:{code_payload.get('coding_mode', 'function')}",
            judge_result_json=json.dumps(judge_res, ensure_ascii=False),
        )
    )

    report = commit_payload.get("final_report")
    if report is not None:
        _persist_report_row(db, session, report)

    _save_state_to_session(session, new_state)
    return {
        "judge": judge_res,
        "review": review,
        "message": commit_payload["interviewer_message"],
        "stage": new_state.stage,
        "status": session.status,
        "finished": session.status == "finished",
    }
