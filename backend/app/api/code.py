"""算法题 API：运行（示例自测）与提交（LangGraph 完整判题 + AI 评审 + 共享终评子图）。"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.api.interview import (
    _engine_for,
    _get_owned_session,
    _load_state,
)
from app.db import get_db
from app.models import InterviewSession, User
from app.schemas.api import CodeRunRequest, CodeRunResponse, CodeSubmitRequest, CodeSubmitResponse
from app.services.code_judger import judge as judge_code
from app.services.code_judger import run_examples
from app.services.interview_graph.service import execute_code_submit_in_tx
from app.services.interview_operations import OperationContext, run_operation
from app.services.question_bank import build_problem_view

router = APIRouter(prefix="/api/interview", tags=["code"])


def _current_coding(session: InterviewSession) -> dict | None:
    """当前题若是算法题，返回 slug + 题面视图；否则 None。"""
    state = _load_state(session)
    if state.stage != "ASKING" or state.cursor >= len(state.plan):
        return None
    q = state.plan[state.cursor]
    if q["type"] != "coding":
        return None
    return build_problem_view(q.get("slug", ""))


def _check_coding_turn(session: InterviewSession, slug: str) -> None:
    if session.status != "active":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="面试已结束")
    state = _load_state(session)
    if state.stage != "ASKING":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="当前不是算法题环节")
    q = state.plan[state.cursor]
    if q["type"] != "coding" or q.get("slug") != slug:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"当前题目不是 {slug}，请按页面提示作答",
        )


@router.post("/session/{session_id}/code/run", response_model=CodeRunResponse)
def run_code_examples(
    session_id: int,
    payload: CodeRunRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CodeRunResponse:
    session = _get_owned_session(db, session_id, current_user.id)
    _check_coding_turn(session, payload.slug)
    problem = build_problem_view(payload.slug)
    if problem is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="题目不存在")
    from app.services.code_judger import get_problem

    cfg = get_problem(payload.slug) or {
        "examples": problem["examples"],
        "method": problem["method"],
        "params": problem["params"],
    }
    result = run_examples(
        payload.code, cfg, language=payload.language, coding_mode=payload.coding_mode
    )
    if result["verdict"] == "unavailable":
        raise HTTPException(status_code=503, detail=result.get("message") or "判题服务暂不可用")
    return CodeRunResponse(
        slug=payload.slug,
        **{k: result[k] for k in ("verdict", "passed", "total", "results", "message") if k in result},
    )


@router.post("/session/{session_id}/code/submit", response_model=CodeSubmitResponse)
def submit_code(
    session_id: int,
    payload: CodeSubmitRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CodeSubmitResponse:
    result = run_operation(
        db,
        session_id,
        current_user.id,
        "code",
        payload.model_dump(),
        lambda session, op_ctx: _submit_code(session, op_ctx, payload, current_user, db),
    )
    return CodeSubmitResponse(**result)


def _submit_code(
    session: InterviewSession,
    op_ctx: OperationContext,
    payload: CodeSubmitRequest,
    current_user: User,
    db: Session,
) -> dict:
    _check_coding_turn(session, payload.slug)
    engine = _engine_for(db, current_user, session.id)
    return execute_code_submit_in_tx(
        session=session,
        db=db,
        state=_load_state(session),
        code_payload=payload.model_dump(),
        engine=engine,
        op_ctx=op_ctx,
        judge_fn=judge_code,
    )
