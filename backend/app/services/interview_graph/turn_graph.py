"""InterviewTurnGraph: Unified LangGraph state machine for intro, text/followup, coding, and final report.

Design guarantees:
- Slim checkpoint state: heavy resume/retrieval payloads stay in GraphRuntimeContext.
- Parallel fan-out: score_node and followup_node execute as sibling graph nodes in the same
  superstep so LangGraph checkpoints each completed sibling via put_writes; resuming after a
  sibling failure skips the already-completed sibling without re-calling its LLM.
- Shared FinalizeReportSubgraph: entered by text, coding, and legacy ASK_BACK flows.
- Transactional side-effect safety: TG trigger writes are emitted as deterministic outbox
  events and committed atomically with PostgreSQL business state.
"""
from __future__ import annotations

import copy
import json
import logging
import time
from typing import Any, Literal, TypedDict

from fastapi import HTTPException, status
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.prompts.interview import ALGO_REVIEW_SYSTEM, FOLLOW_UP_SYSTEM, SCORE_SYSTEM
from app.schemas.interview import InterviewState
from app.services.interview_graph.checkpointer import get_checkpointer
from app.services.interview_graph.finalize_subgraph import build_finalize_subgraph
from app.services.interview_graph.runtime_context import (
    GraphRuntimeContext,
    assert_claim_active,
    bind_runtime_context,
    get_runtime_context,
    maybe_inject_fault,
)
from app.services.interviewer_engine.constants import (
    ANSWER_TRUNCATE,
    MAX_FOLLOW_UPS_PER_QUESTION,
    NON_ANSWER_MAX_SCORE,
    SUMMARIZING_TEXT,
    V1_MAX_FOLLOW_UPS_PER_QUESTION,
)
from app.services.interview_graph.tools import (
    DIFFICULTY_LEVEL_LABEL,
    FETCH_EASIER_QUESTION_SCHEMA,
    FETCH_HARDER_QUESTION_SCHEMA,
    SEARCH_INTERVIEW_QUESTIONS_SCHEMA,
    _norm_text,
    fetch_easier_question,
    fetch_harder_question,
    parse_reliable_difficulty,
    search_interview_questions,
)
from app.services.llm.client import invoke_llm_json_with_tools
from app.services.interviewer_engine.guards import (
    _is_repeat_followup,
    is_non_answer,
    sanitize_score_fields,
)

logger = logging.getLogger(__name__)


class TurnGraphState(TypedDict, total=False):
    # Minimal command input
    session_id: int
    submission_id: str
    command_kind: str  # "answer" | "code"
    answer_text: str
    code_payload: dict[str, Any]
    before_stage: str
    before_cursor: int
    before_rounds_used: int
    qid: str

    # Parallel text turn outputs (written by independent sibling nodes!)
    score_result: dict[str, Any]
    followup_result: dict[str, Any]
    score_ms: float
    followup_ms: float
    skip_followup: bool
    tool_retrieved_ids: list[str]
    tool_trace: list[dict[str, Any]]
    plan_patch: dict[str, Any]
    adaptive_meta_update: dict[str, Any]

    # Coding turn outputs
    judge_result: dict[str, Any]
    code_review: dict[str, Any]
    code_score: float

    # Converged state deltas (slim — only modified question + appended history)
    pq_qid: str
    pq_update: dict[str, Any]
    next_pq_qid: str
    next_pq_update: dict[str, Any]
    intro_text_update: str | None
    history_append: list[dict[str, str]]
    next_cursor: int
    next_stage: str
    next_rounds_used: int
    decision: str  # "followup" | "next_q" | "finish"
    branch_reason: str
    pending_followup_question: str
    pending_followup_ref_candidate: str
    pending_followup_feedback: dict[str, Any]
    tg_last_probe_id: str
    tg_last_project: str
    outbox_events: list[dict[str, Any]]
    node_timings: dict[str, float]

    # Finalization & commit bundle
    interviewer_message: str
    final_report: dict[str, Any] | None
    commit_payload: dict[str, Any]
    commit_ready: bool


def _apply_deltas_to_state(base: InterviewState, state: TurnGraphState) -> InterviewState:
    """Reconstruct working InterviewState in memory by applying slim deltas onto base_state."""
    merged = copy.deepcopy(base.to_dict())
    if state.get("intro_text_update") is not None:
        merged["intro_text"] = state["intro_text_update"]
    if state.get("pq_qid") and state.get("pq_update"):
        merged.setdefault("per_question", {})[state["pq_qid"]] = copy.deepcopy(state["pq_update"])
    if state.get("next_pq_qid") and state.get("next_pq_update"):
        merged.setdefault("per_question", {})[state["next_pq_qid"]] = copy.deepcopy(state["next_pq_update"])
    if state.get("history_append"):
        merged.setdefault("history", []).extend(copy.deepcopy(state["history_append"]))
    if "next_cursor" in state:
        merged["cursor"] = int(state["next_cursor"])
    if "next_stage" in state:
        merged["stage"] = str(state["next_stage"])
    if "next_rounds_used" in state:
        merged["rounds_used"] = int(state["next_rounds_used"])
    if state.get("plan_patch"):
        patch = state["plan_patch"]
        p_idx = int(patch.get("index", -1))
        if 0 <= p_idx < len(merged.get("plan") or []) and isinstance(patch.get("question"), dict):
            merged["plan"][p_idx] = copy.deepcopy(patch["question"])
    if state.get("adaptive_meta_update") is not None:
        merged["adaptive_meta"] = copy.deepcopy(state["adaptive_meta_update"])
    if state.get("tool_trace"):
        merged.setdefault("tool_audit", []).extend(copy.deepcopy(state["tool_trace"]))
    if state.get("tg_last_probe_id"):
        merged["tg_last_probe_id"] = state["tg_last_probe_id"]
    if state.get("tg_last_project"):
        merged["tg_last_project"] = state["tg_last_project"]
    return InterviewState.from_dict(merged)


def _route_entry(state: TurnGraphState) -> Literal["intro", "text", "code", "ask_back"]:
    if state.get("command_kind") == "code":
        return "code"
    stage = str(state.get("before_stage") or "")
    if stage == "INTRO":
        return "intro"
    if stage == "ASKING":
        return "text"
    if stage in {"ASK_BACK", "SUMMARIZING"}:
        return "ask_back"
    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="面试阶段异常")


# ---------- Intro Branch ----------


def _node_intro(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "turn:intro")
    if not ctx.base_state or not ctx.base_state.plan:
        raise ValueError("面试尚未规划")
    answer = str(state.get("answer_text") or "")
    return {
        "intro_text_update": answer,
        "history_append": [{"role": "candidate", "text": answer}],
        "next_stage": "ASKING",
        "next_cursor": 0,
        "next_rounds_used": int(state.get("before_rounds_used", 0)),
        "decision": "next_q",
        "branch_reason": "intro_completed",
    }


# ---------- Text Answer + Parallel Score/Followup Branch ----------


def _prepare_text_contexts(base: InterviewState, engine: Any, answer: str) -> tuple[str, str, str]:
    working = InterviewState.from_dict(copy.deepcopy(base.to_dict()))
    qid = f"q{working.cursor + 1}"
    pq = working.per_question[qid]
    clipped = answer[:ANSWER_TRUNCATE]
    pq["answers"].append(clipped)
    working.history.append({"role": "candidate", "text": answer})
    working.rounds_used += 1
    score_ctx = engine._score_context(working, qid, answer_only=clipped)
    follow_ctx = engine._question_context(working, qid)
    return qid, score_ctx, follow_ctx


def _node_prepare_text_turn(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "turn:prepare_text_turn")
    if not ctx.base_state or not ctx.base_state.plan:
        raise ValueError("面试尚未规划")
    qid, score_ctx, follow_ctx = _prepare_text_contexts(
        ctx.base_state, ctx.engine, str(state.get("answer_text") or "")
    )
    pq = ctx.base_state.per_question.get(qid) or {}
    followups_so_far = int(pq.get("followups_so_far", 0) or 0)
    ctx.extra["score_ctx"] = score_ctx
    ctx.extra["follow_ctx"] = follow_ctx
    return {
        "qid": qid,
        "skip_followup": followups_so_far >= MAX_FOLLOW_UPS_PER_QUESTION,
    }


def _route_text_v2(state: TurnGraphState) -> Literal["parallel", "score_only"]:
    return "score_only" if state.get("skip_followup") else "parallel"


def _node_fanout_text_turn(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    """Explicit fan-out anchor so score_only path never blocks on the parallel join barrier."""
    return {}


def _node_score_only(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    """Score-only path after the single allowed follow-up has been answered."""
    out = _node_score(state, config)
    out["followup_result"] = {}
    out["followup_ms"] = 0.0
    return out


_FOLLOWUP_TOOL_PROMPT_SUFFIX = """

【可选工具：search_interview_questions】
如果候选人在本轮回答中提到了简历和已有检索素材里没有的新技术点、组件、框架或工程细节，
你可以按需调用 `search_interview_questions(query)` 补查真实题库与 MG/KG 候选题。
- 如果调用了工具并采纳了返回候选题，请设置 `source: "retrieved"` 并将 `retrieved_question_id` 设为工具返回的真实 `source_id`。
- 不需要补查时直接输出最终 JSON，不必强行调用工具。"""


def _node_followup_v2(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    """Parallel sibling #2 (v2): follow-up judge with on-demand search_interview_questions tool."""
    ctx = get_runtime_context(config)
    assert_claim_active(ctx)
    maybe_inject_fault(ctx, "turn:followup_node")
    from app.observability.node_trace import trace_node

    base = ctx.base_state
    answer = str(state.get("answer_text") or "")
    follow_ctx = ctx.extra.get("follow_ctx")
    if not follow_ctx and base is not None:
        _, _, follow_ctx = _prepare_text_contexts(base, ctx.engine, answer)

    exclude_ids: set[str] = set()
    exclude_norms: set[str] = set()
    if base is not None:
        for pq_item in base.plan or []:
            for k in ("canonical_question_id", "question_id", "source_id"):
                if pq_item.get(k):
                    exclude_ids.add(str(pq_item[k]))
            if pq_item.get("text"):
                exclude_norms.add(str(pq_item["text"]))
            if pq_item.get("bank_question"):
                exclude_norms.add(str(pq_item["bank_question"]))

    tool_retrieved_ids: list[str] = []

    def _bound_search(query: str = "", limit: int = 4) -> dict[str, Any]:
        res = search_interview_questions(
            query=query,
            limit=limit,
            role_hint=base.target_role if base else "",
            company_hint=base.target_company if base else "",
            exclude_ids=exclude_ids,
            exclude_norms=exclude_norms,
            question_bank=ctx.extra.get("question_bank"),
        )
        for item in res.get("items") or []:
            sid = str(item.get("source_id") or "").strip()
            if sid and sid not in tool_retrieved_ids:
                tool_retrieved_ids.append(sid)
        return res

    t0 = time.perf_counter()
    with trace_node("followup_node", session_id=state["session_id"]):
        raw_judge, tool_trace = invoke_llm_json_with_tools(
            ctx.engine.llm,
            FOLLOW_UP_SYSTEM + _FOLLOWUP_TOOL_PROMPT_SUFFIX,
            follow_ctx + "\n\n【候选人最新回答】\n" + answer,
            tools=[SEARCH_INTERVIEW_QUESTIONS_SCHEMA],
            tool_handlers={"search_interview_questions": _bound_search},
            max_tool_rounds=1,
            max_tool_calls=2,
            tool_timeout_s=6.0,
        )
    assert_claim_active(ctx)
    return {
        "followup_result": raw_judge if isinstance(raw_judge, dict) else {},
        "followup_ms": round((time.perf_counter() - t0) * 1000, 2),
        "tool_retrieved_ids": tool_retrieved_ids,
        "tool_trace": tool_trace,
    }


def _node_score(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    """Parallel sibling #1: independent scorer LLM call."""
    ctx = get_runtime_context(config)
    assert_claim_active(ctx)
    maybe_inject_fault(ctx, "turn:score_node")
    from app.observability.node_trace import trace_node

    score_ctx = ctx.extra.get("score_ctx")
    if not score_ctx and ctx.base_state is not None:
        _, score_ctx, _ = _prepare_text_contexts(
            ctx.base_state, ctx.engine, str(state.get("answer_text") or "")
        )
    t0 = time.perf_counter()
    with trace_node("score_node", session_id=state["session_id"]):
        raw_score = ctx.engine.llm.chat_json(SCORE_SYSTEM, score_ctx)
    assert_claim_active(ctx)
    return {
        "score_result": raw_score if isinstance(raw_score, dict) else {},
        "score_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def _node_followup(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    """Parallel sibling #2: independent follow-up judge LLM call."""
    ctx = get_runtime_context(config)
    assert_claim_active(ctx)
    maybe_inject_fault(ctx, "turn:followup_node")
    from app.observability.node_trace import trace_node

    answer = str(state.get("answer_text") or "")
    follow_ctx = ctx.extra.get("follow_ctx")
    if not follow_ctx and ctx.base_state is not None:
        _, _, follow_ctx = _prepare_text_contexts(ctx.base_state, ctx.engine, answer)
    t0 = time.perf_counter()
    with trace_node("followup_node", session_id=state["session_id"]):
        raw_judge = ctx.engine.llm.chat_json(
            FOLLOW_UP_SYSTEM,
            follow_ctx + "\n\n【候选人最新回答】\n" + answer,
        )
    assert_claim_active(ctx)
    return {
        "followup_result": raw_judge if isinstance(raw_judge, dict) else {},
        "followup_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def _node_converge_text_turn(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    """Join parallel score_node & followup_node, apply all guards, and pick conditional edge."""
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "turn:converge_text_turn")
    from app.observability.node_trace import trace_node
    from app.services.session_guard_log import log_guard

    t_rule0 = time.perf_counter()
    base = ctx.base_state
    assert base is not None
    cursor = int(state["before_cursor"])
    qid = f"q{cursor + 1}"
    pq = copy.deepcopy(base.per_question[qid])
    answer = str(state.get("answer_text") or "")
    clipped = answer[:ANSWER_TRUNCATE]
    pq["answers"].append(clipped)
    rounds_used = int(state["before_rounds_used"]) + 1

    score = dict(state.get("score_result") or {})
    judge = dict(state.get("followup_result") or {})

    with trace_node("score_sanitize", session_id=base.session_id):
        sc, strengths, weaknesses = sanitize_score_fields(
            [clipped],
            score.get("score", 5),
            score.get("strengths"),
            score.get("weaknesses"),
        )
    raw_sc = score.get("score", 5)
    try:
        raw_sc_f = float(raw_sc)
    except (TypeError, ValueError):
        raw_sc_f = 5.0
    if raw_sc_f > NON_ANSWER_MAX_SCORE and sc <= NON_ANSWER_MAX_SCORE + 0.01:
        log_guard(
            base.session_id,
            "score_capped",
            qid=qid,
            score_in=round(raw_sc_f, 1),
            score_out=sc,
        )
    raw_st = [str(x).strip() for x in (score.get("strengths") or []) if str(x).strip()]
    if raw_st and not strengths:
        log_guard(base.session_id, "strengths_cleared", qid=qid, raw_n=len(raw_st))

    ctx.engine._close_turn(pq, clipped, sc, strengths, weaknesses)
    turn_scores = [float(t["score"]) for t in pq.get("turns") or [] if t.get("score") is not None]
    pq["score"] = round(sum(turn_scores) / len(turn_scores), 1) if turn_scores else sc
    pq["strengths"] = strengths
    pq["weaknesses"] = weaknesses

    # Follow-up source grounding verification (prevent hallucinated chain/retrieved IDs)
    source = str(judge.get("source") or "none").strip().lower()
    if source not in {"chain", "retrieved", "free", "none"}:
        source = "none"
    chain_node_id = str(judge.get("chain_node_id") or "").strip()
    retrieved_question_id = str(judge.get("retrieved_question_id") or "").strip()
    valid_chain_nodes = {
        str(node.get("chain_node_id") or f"{pc.get('project')}#node-{i}")
        for pc in (base.project_chains or [])
        for i, node in enumerate(pc.get("chains") or [], 1)
        if isinstance(node, dict)
    }
    valid_tg_nodes = {
        str(node.get("id") or node.get("probe_id"))
        for material in (base.tg_material or [])
        for node in (material.get("nodes") or [])
        if node.get("id") or node.get("probe_id")
    }
    valid_chain_nodes |= valid_tg_nodes
    chain_project = ""
    if chain_node_id:
        for pc in (base.project_chains or []):
            if any(
                str(node.get("chain_node_id") or f"{pc.get('project')}#node-{i}") == chain_node_id
                for i, node in enumerate(pc.get("chains") or [], 1)
                if isinstance(node, dict)
            ):
                chain_project = str(pc.get("project") or "")
                break
    valid_retrieved_ids = {
        str(item.get("canonical_question_id") or item.get("question_id"))
        for item in (base.retrieved_questions or [])
        if item.get("canonical_question_id") or item.get("question_id")
    }
    if source == "chain" and chain_node_id not in valid_chain_nodes:
        source, chain_node_id = "free", ""
    if source == "retrieved" and retrieved_question_id not in valid_retrieved_ids:
        source, retrieved_question_id = "free", ""
    chain_triggered = bool(judge.get("chain_triggered", False))
    if source != "chain":
        chain_triggered = False
        chain_node_id = ""
        chain_project = ""
    if source != "retrieved":
        retrieved_question_id = ""

    followup_feedback = {
        "qid": qid,
        "source": source,
        "chain_triggered": chain_triggered,
        "chain_node_id": chain_node_id,
        "chain_project": chain_project,
        "retrieved_question_id": retrieved_question_id,
        "trigger_evidence": str(judge.get("trigger_evidence") or "").strip()[:500],
        "needs_follow_up": bool(judge.get("needs_follow_up", False)),
        "follow_up_question": str(judge.get("follow_up_question") or "").strip()[:500],
        "answer_excerpt": clipped[:500],
        "applied": False,
    }
    pq.setdefault("followup_events", []).append(followup_feedback)

    needs_follow = bool(judge.get("needs_follow_up", False))
    branch_reason = "followup_not_requested"
    if is_non_answer(pq.get("answers")) or is_non_answer([answer]):
        needs_follow = False
        branch_reason = "non_answer_guard"
        log_guard(base.session_id, "non_answer_no_followup", qid=qid)
    followup_feedback["needs_follow_up"] = needs_follow

    fq = str(judge.get("follow_up_question", "")).strip() if needs_follow else ""
    if fq:
        prior_qs = [
            str(t.get("question") or "").strip()
            for t in (pq.get("turns") or [])
            if str(t.get("question") or "").strip()
        ]
        if _is_repeat_followup(fq, prior_qs, pq.get("answers") or []):
            log_guard(
                base.session_id,
                "followup_repeat_rejected",
                qid=qid,
                follow_q=fq[:80],
            )
            fq = ""
            needs_follow = False
            followup_feedback["needs_follow_up"] = False
            branch_reason = "repeat_followup_rejected"

    if needs_follow and fq:
        if pq["followups_so_far"] >= V1_MAX_FOLLOW_UPS_PER_QUESTION:
            decision = "next_q" if (cursor + 1) < len(base.plan) else "finish"
            branch_reason = "max_followups_per_question_reached"
        elif rounds_used >= base.total_rounds:
            decision = "next_q" if (cursor + 1) < len(base.plan) else "finish"
            branch_reason = "total_rounds_cap_reached"
        else:
            decision = "followup"
            branch_reason = f"followup_accepted:{source}"
    else:
        decision = "next_q" if (cursor + 1) < len(base.plan) else "finish"
        if branch_reason == "followup_not_requested":
            branch_reason = "advance_next_question" if decision == "next_q" else "plan_completed"

    rule_ms = round((time.perf_counter() - t_rule0) * 1000, 2)
    timings = {
        "score_ms": float(state.get("score_ms") or 0.0),
        "followup_ms": float(state.get("followup_ms") or 0.0),
        "rule_validate_ms": rule_ms,
    }
    return {
        "pq_qid": qid,
        "pq_update": pq,
        "history_append": [{"role": "candidate", "text": answer}],
        "next_cursor": cursor,
        "next_stage": "ASKING",
        "next_rounds_used": rounds_used,
        "decision": decision,
        "branch_reason": branch_reason,
        "pending_followup_question": fq if decision == "followup" else "",
        "pending_followup_ref_candidate": str(judge.get("follow_up_reference_answer") or "") if decision == "followup" else "",
        "pending_followup_feedback": followup_feedback,
        "node_timings": timings,
    }


def _node_converge_text_turn_v2(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    """v2 converge: max 1 follow-up per qid, no total_rounds cap, verifies tool source IDs."""
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "turn:converge_text_turn")
    from app.observability.node_trace import trace_node
    from app.services.session_guard_log import log_guard

    t_rule0 = time.perf_counter()
    base = ctx.base_state
    assert base is not None
    cursor = int(state["before_cursor"])
    qid = f"q{cursor + 1}"
    pq = copy.deepcopy(base.per_question[qid])
    answer = str(state.get("answer_text") or "")
    clipped = answer[:ANSWER_TRUNCATE]
    pq["answers"].append(clipped)
    rounds_used = int(state["before_rounds_used"]) + 1

    score = dict(state.get("score_result") or {})
    judge = dict(state.get("followup_result") or {})
    skip_followup = bool(state.get("skip_followup")) or int(pq.get("followups_so_far", 0) or 0) >= MAX_FOLLOW_UPS_PER_QUESTION

    with trace_node("score_sanitize", session_id=base.session_id):
        sc, strengths, weaknesses = sanitize_score_fields(
            [clipped],
            score.get("score", 5),
            score.get("strengths"),
            score.get("weaknesses"),
        )
    raw_sc = score.get("score", 5)
    try:
        raw_sc_f = float(raw_sc)
    except (TypeError, ValueError):
        raw_sc_f = 5.0
    if raw_sc_f > NON_ANSWER_MAX_SCORE and sc <= NON_ANSWER_MAX_SCORE + 0.01:
        log_guard(
            base.session_id,
            "score_capped",
            qid=qid,
            score_in=round(raw_sc_f, 1),
            score_out=sc,
        )
    raw_st = [str(x).strip() for x in (score.get("strengths") or []) if str(x).strip()]
    if raw_st and not strengths:
        log_guard(base.session_id, "strengths_cleared", qid=qid, raw_n=len(raw_st))

    ctx.engine._close_turn(pq, clipped, sc, strengths, weaknesses)
    turn_scores = [float(t["score"]) for t in pq.get("turns") or [] if t.get("score") is not None]
    pq["score"] = round(sum(turn_scores) / len(turn_scores), 1) if turn_scores else sc
    pq["strengths"] = strengths
    pq["weaknesses"] = weaknesses

    tool_trace = copy.deepcopy(list(state.get("tool_trace") or []))

    if skip_followup:
        decision = "next_q" if (cursor + 1) < len(base.plan) else "finish"
        branch_reason = "followup_quota_exhausted_score_only"
        rule_ms = round((time.perf_counter() - t_rule0) * 1000, 2)
        return {
            "pq_qid": qid,
            "pq_update": pq,
            "history_append": [{"role": "candidate", "text": answer}],
            "next_cursor": cursor,
            "next_stage": "ASKING",
            "next_rounds_used": rounds_used,
            "decision": decision,
            "branch_reason": branch_reason,
            "pending_followup_question": "",
            "pending_followup_ref_candidate": "",
            "pending_followup_feedback": {},
            "tool_trace": tool_trace,
            "node_timings": {
                "score_ms": float(state.get("score_ms") or 0.0),
                "followup_ms": 0.0,
                "rule_validate_ms": rule_ms,
            },
        }

    # Source grounding verification (including real source IDs returned by search_interview_questions this turn!)
    source = str(judge.get("source") or "none").strip().lower()
    if source == "tool":
        source = "retrieved"
    if source not in {"chain", "retrieved", "free", "none"}:
        source = "none"
    chain_node_id = str(judge.get("chain_node_id") or "").strip()
    retrieved_question_id = str(judge.get("retrieved_question_id") or "").strip()
    valid_chain_nodes = {
        str(node.get("chain_node_id") or f"{pc.get('project')}#node-{i}")
        for pc in (base.project_chains or [])
        for i, node in enumerate(pc.get("chains") or [], 1)
        if isinstance(node, dict)
    }
    valid_tg_nodes = {
        str(node.get("id") or node.get("probe_id"))
        for material in (base.tg_material or [])
        for node in (material.get("nodes") or [])
        if node.get("id") or node.get("probe_id")
    }
    valid_chain_nodes |= valid_tg_nodes
    chain_project = ""
    if chain_node_id:
        for pc in (base.project_chains or []):
            if any(
                str(node.get("chain_node_id") or f"{pc.get('project')}#node-{i}") == chain_node_id
                for i, node in enumerate(pc.get("chains") or [], 1)
                if isinstance(node, dict)
            ):
                chain_project = str(pc.get("project") or "")
                break
    tool_retrieved_set = {str(x).strip() for x in (state.get("tool_retrieved_ids") or []) if str(x).strip()}
    valid_retrieved_ids = {
        str(item.get("canonical_question_id") or item.get("question_id"))
        for item in (base.retrieved_questions or [])
        if item.get("canonical_question_id") or item.get("question_id")
    } | tool_retrieved_set

    if source == "chain" and chain_node_id not in valid_chain_nodes:
        source, chain_node_id = "free", ""
    if source == "retrieved" and retrieved_question_id not in valid_retrieved_ids:
        source, retrieved_question_id = "free", ""
    chain_triggered = bool(judge.get("chain_triggered", False))
    if source != "chain":
        chain_triggered = False
        chain_node_id = ""
        chain_project = ""
    if source != "retrieved":
        retrieved_question_id = ""

    from_tool = bool(source == "retrieved" and retrieved_question_id in tool_retrieved_set)
    followup_feedback = {
        "qid": qid,
        "source": source,
        "chain_triggered": chain_triggered,
        "chain_node_id": chain_node_id,
        "chain_project": chain_project,
        "retrieved_question_id": retrieved_question_id,
        "from_tool_search": from_tool,
        "trigger_evidence": str(judge.get("trigger_evidence") or "").strip()[:500],
        "needs_follow_up": bool(judge.get("needs_follow_up", False)),
        "follow_up_question": str(judge.get("follow_up_question") or "").strip()[:500],
        "answer_excerpt": clipped[:500],
        "applied": False,
    }
    pq.setdefault("followup_events", []).append(followup_feedback)

    needs_follow = bool(judge.get("needs_follow_up", False))
    branch_reason = "followup_not_requested"
    if is_non_answer(pq.get("answers")) or is_non_answer([answer]):
        needs_follow = False
        branch_reason = "non_answer_guard"
        log_guard(base.session_id, "non_answer_no_followup", qid=qid)
    followup_feedback["needs_follow_up"] = needs_follow

    fq = str(judge.get("follow_up_question", "")).strip() if needs_follow else ""
    if fq:
        prior_qs = [
            str(t.get("question") or "").strip()
            for t in (pq.get("turns") or [])
            if str(t.get("question") or "").strip()
        ]
        if _is_repeat_followup(fq, prior_qs, pq.get("answers") or []):
            log_guard(
                base.session_id,
                "followup_repeat_rejected",
                qid=qid,
                follow_q=fq[:80],
            )
            fq = ""
            needs_follow = False
            followup_feedback["needs_follow_up"] = False
            branch_reason = "repeat_followup_rejected"

    # Per-qid max 1 follow-up; total_rounds does NOT block follow-ups in v2!
    if needs_follow and fq:
        if int(pq.get("followups_so_far", 0) or 0) >= MAX_FOLLOW_UPS_PER_QUESTION:
            decision = "next_q" if (cursor + 1) < len(base.plan) else "finish"
            branch_reason = "max_followups_per_question_reached"
        else:
            decision = "followup"
            branch_reason = f"followup_accepted:{source}"
            if from_tool:
                for entry in tool_trace:
                    if entry.get("tool_name") == "search_interview_questions" and entry.get("ok"):
                        entry["adopted"] = True
    else:
        decision = "next_q" if (cursor + 1) < len(base.plan) else "finish"
        if branch_reason == "followup_not_requested":
            branch_reason = "advance_next_question" if decision == "next_q" else "plan_completed"

    rule_ms = round((time.perf_counter() - t_rule0) * 1000, 2)
    return {
        "pq_qid": qid,
        "pq_update": pq,
        "history_append": [{"role": "candidate", "text": answer}],
        "next_cursor": cursor,
        "next_stage": "ASKING",
        "next_rounds_used": rounds_used,
        "decision": decision,
        "branch_reason": branch_reason,
        "pending_followup_question": fq if decision == "followup" else "",
        "pending_followup_ref_candidate": str(judge.get("follow_up_reference_answer") or "") if decision == "followup" else "",
        "pending_followup_feedback": followup_feedback,
        "tool_trace": tool_trace,
        "node_timings": {
            "score_ms": float(state.get("score_ms") or 0.0),
            "followup_ms": float(state.get("followup_ms") or 0.0),
            "rule_validate_ms": rule_ms,
        },
    }


_ADAPT_DIFFICULTY_SYSTEM = """你是面试难度自适应协调员。
系统规则已经根据候选人连续两道同类主问的表现，决定对下一道尚未发出的主问进行难度调整。
请严格调用唯一开放的工具（fetch_harder_question 或 fetch_easier_question）检索带可靠难度标签的候选题，
然后从工具返回的候选中选出最贴合考察方向的一道。

只输出 JSON：
{
  "selected_source_id": "工具返回的真实 source_id（若无合适候选则为空字符串）",
  "reason": "一句话说明为什么选这道题"
}"""


def _node_adapt_difficulty(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    """After a main question settles and before ask_next_node, optionally swap next unsent question."""
    ctx = get_runtime_context(config)
    assert_claim_active(ctx)
    maybe_inject_fault(ctx, "turn:adapt_difficulty")

    base = ctx.base_state
    assert base is not None
    settled_cursor = int(state["before_cursor"])
    next_cursor = int(state.get("next_cursor", settled_cursor + 1))
    settled_q = base.plan[settled_cursor]
    settled_qid = str(settled_q.get("qid") or f"q{settled_cursor + 1}")
    settled_type = str(settled_q.get("type") or "")
    pq = state.get("pq_update") or base.per_question.get(settled_qid) or {}

    adaptive = copy.deepcopy(base.adaptive_meta or {})
    streak: list[dict[str, Any]] = list(adaptive.get("streak") or [])
    swaps: list[dict[str, Any]] = list(adaptive.get("swaps") or [])
    tool_trace = copy.deepcopy(list(state.get("tool_trace") or []))

    # Record each settled comparable main question ONCE using its final question-level score.
    raw_score = pq.get("score")
    score_val: float | None = None
    try:
        if raw_score is not None:
            score_val = float(raw_score)
    except (TypeError, ValueError):
        score_val = None

    if settled_type in {"ba_gu", "project"} and score_val is not None:
        if not streak or streak[-1].get("qid") != settled_qid:
            streak.append(
                {
                    "qid": settled_qid,
                    "type": settled_type,
                    "score": round(score_val, 2),
                }
            )
            streak = streak[-10:]

    if next_cursor >= len(base.plan):
        adaptive["streak"] = streak
        adaptive["swaps"] = swaps
        return {"adaptive_meta_update": adaptive, "tool_trace": tool_trace}

    next_q = copy.deepcopy(base.plan[next_cursor])
    next_qid = str(next_q.get("qid") or f"q{next_cursor + 1}")
    next_type = str(next_q.get("type") or "")

    def _keep(direction: str, reason: str, extra_trace: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        if extra_trace:
            tool_trace.extend(extra_trace)
        if direction in {"harder", "easier"}:
            swaps.append(
                {
                    "at_cursor": next_cursor,
                    "qid": next_qid,
                    "direction": direction,
                    "status": "kept_original",
                    "reason": reason,
                    "trigger_qids": [s["qid"] for s in streak[-2:]],
                    "trigger_scores": [s["score"] for s in streak[-2:]],
                    "old_source_id": str(next_q.get("canonical_question_id") or next_q.get("question_id") or next_q.get("source_id") or ""),
                    "new_source_id": "",
                }
            )
        adaptive["streak"] = streak
        adaptive["swaps"] = swaps[-20:]
        return {"adaptive_meta_update": adaptive, "tool_trace": tool_trace}

    # Only swap adaptable text question types (keep coding and HR untouched)
    if next_type not in {"ba_gu", "project"}:
        return _keep("none", "non_adaptable_question_type")

    # Need 2 consecutive settled main questions of the same type as next_q
    if len(streak) < 2:
        return _keep("none", "insufficient_streak")
    s1, s2 = streak[-2], streak[-1]
    if s1.get("type") != next_type or s2.get("type") != next_type:
        return _keep("none", "type_not_comparable")

    direction = "none"
    if float(s1["score"]) >= 8.0 and float(s2["score"]) >= 8.0:
        direction = "harder"
    elif float(s1["score"]) <= 4.0 and float(s2["score"]) <= 4.0:
        direction = "easier"
    else:
        return _keep("none", "threshold_not_met")

    cur_diff = parse_reliable_difficulty(next_q)
    if cur_diff is None:
        return _keep(direction, "missing_reliable_difficulty_label")
    if direction == "harder" and cur_diff >= 3:
        return _keep(direction, "already_max_difficulty")
    if direction == "easier" and cur_diff <= 1:
        return _keep(direction, "already_min_difficulty")

    # Build server-enforced exclusion set (all asked + remaining planned questions)
    server_exclude_ids: set[str] = set()
    server_exclude_norms: set[str] = set()
    for pq_item in base.plan or []:
        for k in ("canonical_question_id", "question_id", "source_id"):
            if pq_item.get(k):
                server_exclude_ids.add(str(pq_item[k]).strip())
        for k in ("text", "bank_question"):
            if pq_item.get(k):
                server_exclude_norms.add(_norm_text(pq_item[k]))
    for avoid in base.avoid_topics or []:
        if avoid:
            server_exclude_norms.add(_norm_text(avoid))

    returned_by_id: dict[str, dict[str, Any]] = {}
    tool_name = "fetch_harder_question" if direction == "harder" else "fetch_easier_question"
    tool_schema = FETCH_HARDER_QUESTION_SCHEMA if direction == "harder" else FETCH_EASIER_QUESTION_SCHEMA

    def _bound_fetch(concept: str = "", exclude_ids: list[str] | None = None) -> dict[str, Any]:
        fn = fetch_harder_question if direction == "harder" else fetch_easier_question
        res = fn(
            concept=concept or str(next_q.get("topic") or next_q.get("text") or ""),
            exclude_ids=exclude_ids or [],
            server_exclude_ids=server_exclude_ids,
            server_exclude_norms=server_exclude_norms,
            expected_category=next_type,
            current_difficulty=cur_diff,
            question_bank=ctx.extra.get("question_bank"),
        )
        for cand in res.get("candidates") or []:
            sid = str(cand.get("source_id") or "").strip()
            if sid:
                returned_by_id[sid] = cand
        return res

    user_prompt = (
        f"调整方向：{direction}（{'升难' if direction == 'harder' else '降难'}）\n"
        f"连续两道同类主问得分：{s1['qid']}={s1['score']}/10, {s2['qid']}={s2['score']}/10\n"
        f"下一道原计划主问（{next_qid}，题型={next_type}，当前难度={DIFFICULTY_LEVEL_LABEL[cur_diff]}）：\n"
        f"- 主题：{next_q.get('topic')}\n"
        f"- 题干：{next_q.get('text')}\n"
        f"请调用 `{tool_name}` 检索候选并选出最合适的替换题。"
    )

    try:
        decision_json, adapt_trace = invoke_llm_json_with_tools(
            ctx.engine.llm,
            _ADAPT_DIFFICULTY_SYSTEM,
            user_prompt,
            tools=[tool_schema],
            tool_handlers={tool_name: _bound_fetch},
            max_tool_rounds=1,
            max_tool_calls=1,
            tool_timeout_s=6.0,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("adapt_difficulty_node failed session=%s err=%s", base.session_id, str(exc)[:160])
        return _keep(direction, f"tool_or_llm_failed:{str(exc)[:80]}")

    assert_claim_active(ctx)
    if not returned_by_id:
        return _keep(direction, "no_candidate_or_tool_not_called", adapt_trace)

    chosen_id = str((decision_json or {}).get("selected_source_id") or "").strip()
    cand = returned_by_id.get(chosen_id)
    if cand is None:
        return _keep(direction, "selected_id_not_in_tool_results", adapt_trace)

    # Strict server-side validation before accepting replacement
    cand_diff = parse_reliable_difficulty(cand)
    cand_norm = _norm_text(cand.get("question"))
    if (
        cand.get("category") != next_type
        or cand_diff is None
        or (direction == "harder" and cand_diff <= cur_diff)
        or (direction == "easier" and cand_diff >= cur_diff)
        or chosen_id in server_exclude_ids
        or not cand_norm
        or cand_norm in server_exclude_norms
    ):
        return _keep(direction, "candidate_failed_server_validation", adapt_trace)

    old_source_id = str(
        next_q.get("canonical_question_id") or next_q.get("question_id") or next_q.get("source_id") or ""
    )
    old_text = str(next_q.get("text") or "")
    new_q = copy.deepcopy(next_q)
    new_q["topic"] = str(cand.get("topic") or next_q.get("topic") or "")[:80]
    new_q["text"] = str(cand["question"])[:300]
    new_q["rubric"] = str(cand.get("rubric") or next_q.get("rubric") or "")
    new_q["bank_question"] = str(cand["question"])[:300]
    new_q["bank_answer"] = str(cand.get("reference_answer") or "")
    new_q["source_id"] = chosen_id
    new_q["canonical_question_id"] = chosen_id
    new_q["difficulty"] = DIFFICULTY_LEVEL_LABEL[cand_diff]
    new_q["difficulty_level"] = cand_diff
    if cand.get("company"):
        new_q["original_company"] = str(cand["company"])
    new_q["adapted_from"] = {
        "direction": direction,
        "trigger_qids": [s1["qid"], s2["qid"]],
        "trigger_scores": [s1["score"], s2["score"]],
        "old_source_id": old_source_id,
        "old_question": old_text[:200],
        "old_difficulty": DIFFICULTY_LEVEL_LABEL[cur_diff],
        "new_source_id": chosen_id,
        "new_difficulty": DIFFICULTY_LEVEL_LABEL[cand_diff],
        "reason": str((decision_json or {}).get("reason") or "")[:200],
    }

    for entry in adapt_trace:
        if entry.get("tool_name") == tool_name and entry.get("ok"):
            entry["adopted"] = True
    tool_trace.extend(adapt_trace)

    swaps.append(
        {
            "at_cursor": next_cursor,
            "qid": next_qid,
            "direction": direction,
            "status": "swapped",
            "reason": str((decision_json or {}).get("reason") or "")[:200],
            "trigger_qids": [s1["qid"], s2["qid"]],
            "trigger_scores": [s1["score"], s2["score"]],
            "old_source_id": old_source_id,
            "new_source_id": chosen_id,
            "old_difficulty": cur_diff,
            "new_difficulty": cand_diff,
        }
    )
    # Reset consecutive streak after a successful swap!
    adaptive["streak"] = []
    adaptive["swaps"] = swaps[-20:]
    return {
        "plan_patch": {"index": next_cursor, "question": new_q},
        "adaptive_meta_update": adaptive,
        "tool_trace": tool_trace,
    }


def _route_after_converge(state: TurnGraphState) -> Literal["followup", "next_q", "finish"]:
    dec = state.get("decision")
    if dec == "followup":
        return "followup"
    if dec == "finish":
        return "finish"
    return "next_q"


def _node_apply_followup(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "turn:apply_followup")
    base = ctx.base_state
    assert base is not None
    cursor = int(state["before_cursor"])
    q = base.plan[cursor]
    pq = copy.deepcopy(state["pq_update"])
    fq = str(state.get("pending_followup_question") or "")
    feedback = copy.deepcopy(state.get("pending_followup_feedback") or {})

    pq["followups_so_far"] = int(pq.get("followups_so_far", 0)) + 1
    pq["pending_asked_text"] = fq
    pq["pending_reference_answer"] = ctx.engine._usable_reference(
        state.get("pending_followup_ref_candidate"), q, fq
    )
    feedback["applied"] = True
    pq["pending_followup_feedback"] = feedback
    if pq.get("followup_events"):
        pq["followup_events"][-1]["applied"] = True

    # Stage deterministic TG outbox event instead of writing TG directly before DB commit!
    outbox: list[dict[str, Any]] = []
    tg_last_probe_id = base.tg_last_probe_id
    tg_last_project = base.tg_last_project

    valid_tg_nodes = {
        str(node.get("id") or node.get("probe_id"))
        for material in (base.tg_material or [])
        for node in (material.get("nodes") or [])
        if node.get("id") or node.get("probe_id")
    }
    source = feedback.get("source")
    chain_triggered = bool(feedback.get("chain_triggered"))
    chain_node_id = str(feedback.get("chain_node_id") or "")
    chain_project = str(feedback.get("chain_project") or "")
    probe_id = ""
    if source == "chain" and chain_triggered:
        probe_id = chain_node_id if chain_node_id in valid_tg_nodes else ""
        if not probe_id:
            for pc in (base.project_chains or []):
                for node in pc.get("chains") or []:
                    if str(node.get("chain_node_id") or "") == chain_node_id:
                        probe_id = str(node.get("tg_probe_id") or "")
                        break
                if probe_id:
                    break
    if not chain_project and chain_node_id:
        for material in (base.tg_material or []):
            if any(
                str(node.get("id") or node.get("probe_id")) == chain_node_id
                for node in (material.get("nodes") or [])
            ):
                chain_project = str(material.get("project") or material.get("project_id") or "")
                break
    if probe_id:
        prev_probe = base.tg_last_probe_id if base.tg_last_project == chain_project else None
        outbox.append(
            {
                "event_id": f"tg_trigger:{base.session_id}:{state['submission_id']}:{probe_id}",
                "event_type": "tg_trigger",
                "payload": {
                    "probe_id": probe_id,
                    "session_id": base.session_id,
                    "previous_probe_id": prev_probe,
                },
            }
        )
        tg_last_probe_id = probe_id
        tg_last_project = chain_project

    ctx.engine._stream_interviewer_message(fq)
    history_append = list(state.get("history_append") or []) + [{"role": "interviewer", "text": fq}]
    return {
        "pq_update": pq,
        "history_append": history_append,
        "interviewer_message": fq,
        "tg_last_probe_id": tg_last_probe_id,
        "tg_last_project": tg_last_project,
        "outbox_events": outbox,
    }


def _node_summarize_q(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "turn:summarize_q")
    from app.observability.node_trace import trace_node

    base = ctx.base_state
    assert base is not None
    cursor = int(state["before_cursor"])
    qid = f"q{cursor + 1}"
    pq = copy.deepcopy(state["pq_update"])
    working = _apply_deltas_to_state(base, state)
    with trace_node("question_summary", session_id=base.session_id):
        pq["summary"] = ctx.engine._make_summary(working, qid, pq)

    next_cursor = cursor + 1
    history_append = list(state.get("history_append") or [])
    updates: dict[str, Any] = {
        "pq_update": pq,
        "next_cursor": next_cursor,
    }
    if next_cursor >= len(base.plan):
        updates["next_stage"] = "SUMMARIZING"
        ctx.engine._stream_interviewer_message(SUMMARIZING_TEXT)
        history_append.append({"role": "interviewer", "text": SUMMARIZING_TEXT})
        updates["history_append"] = history_append
        updates["interviewer_message"] = SUMMARIZING_TEXT
    return updates


# ---------- Coding Submit Branch ----------


def _node_judge_code(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "turn:judge_code")
    from app.services.code_judger import judge as default_judge_code
    from app.services.question_bank import build_problem_view

    base = ctx.base_state
    assert base is not None
    cp = state.get("code_payload") or {}
    slug = str(cp.get("slug") or "")
    if base.stage != "ASKING":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="当前不是算法题环节")
    q = base.plan[base.cursor]
    if q.get("type") != "coding" or q.get("slug") != slug:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"当前题目不是 {slug}，请按页面提示作答",
        )
    problem = build_problem_view(slug)
    if problem is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="题目不存在")

    judge_fn = ctx.judge_fn or default_judge_code
    result = judge_fn(
        cp["code"],
        slug,
        language=cp.get("language", "python"),
        coding_mode=cp.get("coding_mode", "function"),
    )
    if result.get("final") == "unavailable" or result.get("verdict") == "unavailable":
        raise HTTPException(status_code=503, detail="判题服务暂不可用，请稍后重试")
    return {"judge_result": result}


def _node_review_code(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "turn:review_code")
    from app.services.question_bank import build_problem_view

    cp = state.get("code_payload") or {}
    problem = build_problem_view(str(cp.get("slug") or ""))
    assert problem is not None
    judge_res = state["judge_result"]
    review = ctx.engine.llm.chat_json(
        ALGO_REVIEW_SYSTEM,
        (
            f"【题目】\n{problem['title']}（{problem['difficulty']}）\n"
            f"{problem['description']}\n\n"
            f"【候选人代码】\n{str(cp.get('code') or '')[:3000]}\n\n"
            f"【判题结果】\n{json.dumps(judge_res, ensure_ascii=False)[:4000]}"
        ),
    )
    score = max(1.0, min(10.0, float((review or {}).get("score", 5))))
    review = {**(review or {}), "score": score}
    return {"code_review": review, "code_score": score}


def _node_advance_code(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "turn:advance_code")
    base = ctx.base_state
    assert base is not None
    cursor = int(state["before_cursor"])
    q = base.plan[cursor]
    qid = f"q{cursor + 1}"
    pq = copy.deepcopy(base.per_question[qid])
    verdict = str(state["judge_result"]["final"])
    score = float(state["code_score"])
    review = state["code_review"]

    ans = f"[代码提交] 判定：{verdict}"
    pq["answers"].append(ans)
    pq["score"] = score
    highlight = str(review.get("highlight", "")).strip()
    issues = [str(x) for x in review.get("issues", []) if str(x).strip()]
    pq["strengths"] = [highlight] if highlight else []
    pq["weaknesses"] = issues[:2]
    if not pq.get("pending_asked_text"):
        pq["pending_asked_text"] = q.get("topic") or "算法题"
    ctx.engine._close_turn(pq, ans, score, pq["strengths"], pq["weaknesses"])

    history_append = [{"role": "candidate", "text": f"[算法题作答] 判定：{verdict}"}]
    rounds_used = int(state["before_rounds_used"]) + 1
    working = _apply_deltas_to_state(
        base,
        {
            "pq_qid": qid,
            "pq_update": pq,
            "history_append": history_append,
            "next_rounds_used": rounds_used,
        },
    )
    pq["summary"] = ctx.engine._make_summary(working, qid, pq)
    next_cursor = cursor + 1
    if next_cursor < len(base.plan):
        return {
            "pq_qid": qid,
            "pq_update": pq,
            "history_append": history_append,
            "next_cursor": next_cursor,
            "next_stage": "ASKING",
            "next_rounds_used": rounds_used,
            "decision": "next_q",
            "branch_reason": "coding_advance_next_question",
        }
    history_append.append({"role": "interviewer", "text": SUMMARIZING_TEXT})
    return {
        "pq_qid": qid,
        "pq_update": pq,
        "history_append": history_append,
        "next_cursor": next_cursor,
        "next_stage": "SUMMARIZING",
        "next_rounds_used": rounds_used,
        "decision": "finish",
        "branch_reason": "coding_plan_completed",
        "interviewer_message": SUMMARIZING_TEXT,
    }


def _route_after_code(state: TurnGraphState) -> Literal["next_q", "finish"]:
    return "finish" if state.get("decision") == "finish" else "next_q"


# ---------- Legacy ASK_BACK Branch ----------


def _node_ask_back(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "turn:ask_back")
    return {
        "next_stage": "SUMMARIZING",
        "next_cursor": int(state["before_cursor"]),
        "next_rounds_used": int(state["before_rounds_used"]),
        "decision": "finish",
        "branch_reason": "legacy_ask_back_finalize",
    }


# ---------- Shared Ask Next & Shared Finalize Subgraph ----------


def _node_ask_next(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "turn:ask_next")
    from app.observability.node_trace import trace_node

    base = ctx.base_state
    assert base is not None
    working = _apply_deltas_to_state(base, state)
    with trace_node("ask_question", session_id=base.session_id):
        message = ctx.engine._ask_question(working)
    next_qid = working.plan[working.cursor]["qid"]
    history_append = list(state.get("history_append") or []) + [{"role": "interviewer", "text": message}]
    return {
        "next_pq_qid": next_qid,
        "next_pq_update": copy.deepcopy(working.per_question[next_qid]),
        "history_append": history_append,
        "interviewer_message": message,
    }


_FINALIZE_SUBGRAPH = build_finalize_subgraph()


def _node_finalize_report(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    """Invoke shared FinalizeReportSubgraph with slim state patch."""
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "turn:finalize_report")
    base = ctx.base_state
    assert base is not None
    working = _apply_deltas_to_state(base, state)
    patch = {
        "stage": working.stage,
        "cursor": working.cursor,
        "rounds_used": working.rounds_used,
        "per_question": working.per_question,
        "history": working.history,
        "intro_text": working.intro_text,
    }
    sub_out = _FINALIZE_SUBGRAPH.invoke(
        {"session_id": base.session_id, "working_state_patch": patch},
        config={"configurable": {"run_token": config["configurable"]["run_token"]}},
    )
    return {
        "next_stage": "FINISHED",
        "final_report": sub_out["final_report"],
        "interviewer_message": "面试结束，报告已生成。",
    }


def _node_build_turn_commit(state: TurnGraphState, config: RunnableConfig) -> dict[str, Any]:
    """Assemble the compact, idempotent commit_payload for PostgreSQL transaction."""
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "turn:build_turn_commit")
    payload: dict[str, Any] = {
        "command_kind": state.get("command_kind", "answer"),
        "before_stage": state.get("before_stage", ""),
        "before_cursor": int(state.get("before_cursor", 0)),
        "intro_text_update": state.get("intro_text_update"),
        "pq_qid": state.get("pq_qid", ""),
        "pq_update": state.get("pq_update"),
        "next_pq_qid": state.get("next_pq_qid", ""),
        "next_pq_update": state.get("next_pq_update"),
        "history_append": list(state.get("history_append") or []),
        "next_cursor": int(state.get("next_cursor", state.get("before_cursor", 0))),
        "next_stage": str(state.get("next_stage", state.get("before_stage", ""))),
        "next_rounds_used": int(state.get("next_rounds_used", state.get("before_rounds_used", 0))),
        "decision": str(state.get("decision", "")),
        "branch_reason": str(state.get("branch_reason", "")),
        "interviewer_message": str(state.get("interviewer_message") or ""),
        "final_report": state.get("final_report"),
        "judge_result": state.get("judge_result"),
        "code_review": state.get("code_review"),
        "code_score": state.get("code_score"),
        "tg_last_probe_id": state.get("tg_last_probe_id"),
        "tg_last_project": state.get("tg_last_project"),
        "plan_patch": state.get("plan_patch"),
        "adaptive_meta_update": state.get("adaptive_meta_update"),
        "tool_trace": list(state.get("tool_trace") or []),
        "outbox_events": list(state.get("outbox_events") or []),
        "node_timings": dict(state.get("node_timings") or {}),
    }
    return {"commit_payload": payload, "commit_ready": True}


def _compile_turn_graph_v1(checkpointer: Any = None):
    builder = StateGraph(TurnGraphState)

    builder.add_node("intro_node", _node_intro)
    builder.add_node("prepare_text_turn", _node_prepare_text_turn)
    builder.add_node("score_node", _node_score)
    builder.add_node("followup_node", _node_followup)
    builder.add_node("converge_text_turn", _node_converge_text_turn)
    builder.add_node("apply_followup_node", _node_apply_followup)
    builder.add_node("summarize_q_node", _node_summarize_q)
    builder.add_node("judge_code_node", _node_judge_code)
    builder.add_node("review_code_node", _node_review_code)
    builder.add_node("advance_code_node", _node_advance_code)
    builder.add_node("ask_back_node", _node_ask_back)
    builder.add_node("ask_next_node", _node_ask_next)
    builder.add_node("finalize_report", _node_finalize_report)
    builder.add_node("build_turn_commit", _node_build_turn_commit)

    builder.add_conditional_edges(
        START,
        _route_entry,
        {
            "intro": "intro_node",
            "text": "prepare_text_turn",
            "code": "judge_code_node",
            "ask_back": "ask_back_node",
        },
    )

    # Intro -> ask first question -> commit
    builder.add_edge("intro_node", "ask_next_node")

    # Text -> parallel score + followup -> converge -> conditional edge
    builder.add_edge("prepare_text_turn", "score_node")
    builder.add_edge("prepare_text_turn", "followup_node")
    builder.add_edge(["score_node", "followup_node"], "converge_text_turn")
    builder.add_conditional_edges(
        "converge_text_turn",
        _route_after_converge,
        {
            "followup": "apply_followup_node",
            "next_q": "summarize_q_node",
            "finish": "summarize_q_node",
        },
    )
    builder.add_edge("apply_followup_node", "build_turn_commit")
    builder.add_conditional_edges(
        "summarize_q_node",
        lambda st: "finish" if st.get("decision") == "finish" else "next_q",
        {
            "next_q": "ask_next_node",
            "finish": "finalize_report",
        },
    )

    # Code -> judge -> review -> advance -> conditional edge
    builder.add_edge("judge_code_node", "review_code_node")
    builder.add_edge("review_code_node", "advance_code_node")
    builder.add_conditional_edges(
        "advance_code_node",
        _route_after_code,
        {
            "next_q": "ask_next_node",
            "finish": "finalize_report",
        },
    )

    # Legacy ASK_BACK -> finalize
    builder.add_edge("ask_back_node", "finalize_report")

    # Shared exits
    builder.add_edge("ask_next_node", "build_turn_commit")
    builder.add_edge("finalize_report", "build_turn_commit")
    builder.add_edge("build_turn_commit", END)

    return builder.compile(checkpointer=checkpointer or get_checkpointer())


def _compile_turn_graph_v2(checkpointer: Any = None):
    builder = StateGraph(TurnGraphState)

    builder.add_node("intro_node", _node_intro)
    builder.add_node("prepare_text_turn", _node_prepare_text_turn)
    builder.add_node("fanout_text_turn", _node_fanout_text_turn)
    builder.add_node("score_node", _node_score)
    builder.add_node("followup_node", _node_followup_v2)
    builder.add_node("score_only_node", _node_score_only)
    builder.add_node("converge_text_turn", _node_converge_text_turn_v2)
    builder.add_node("apply_followup_node", _node_apply_followup)
    builder.add_node("summarize_q_node", _node_summarize_q)
    builder.add_node("adapt_difficulty_node", _node_adapt_difficulty)
    builder.add_node("judge_code_node", _node_judge_code)
    builder.add_node("review_code_node", _node_review_code)
    builder.add_node("advance_code_node", _node_advance_code)
    builder.add_node("ask_back_node", _node_ask_back)
    builder.add_node("ask_next_node", _node_ask_next)
    builder.add_node("finalize_report", _node_finalize_report)
    builder.add_node("build_turn_commit", _node_build_turn_commit)

    builder.add_conditional_edges(
        START,
        _route_entry,
        {
            "intro": "intro_node",
            "text": "prepare_text_turn",
            "code": "judge_code_node",
            "ask_back": "ask_back_node",
        },
    )

    # Intro -> ask first question -> commit
    builder.add_edge("intro_node", "ask_next_node")

    # Text (v2):
    # - 1st answer (followups_so_far == 0): fanout_text_turn -> parallel score_node || followup_node -> converge
    # - After 1st follow-up (followups_so_far >= 1): score_only_node -> converge (skips followup_node & tools)
    builder.add_conditional_edges(
        "prepare_text_turn",
        _route_text_v2,
        {
            "parallel": "fanout_text_turn",
            "score_only": "score_only_node",
        },
    )
    builder.add_edge("fanout_text_turn", "score_node")
    builder.add_edge("fanout_text_turn", "followup_node")
    builder.add_edge(["score_node", "followup_node"], "converge_text_turn")
    builder.add_edge("score_only_node", "converge_text_turn")

    builder.add_conditional_edges(
        "converge_text_turn",
        _route_after_converge,
        {
            "followup": "apply_followup_node",
            "next_q": "summarize_q_node",
            "finish": "summarize_q_node",
        },
    )
    builder.add_edge("apply_followup_node", "build_turn_commit")
    builder.add_conditional_edges(
        "summarize_q_node",
        lambda st: "finish" if st.get("decision") == "finish" else "next_q",
        {
            "next_q": "adapt_difficulty_node",
            "finish": "finalize_report",
        },
    )
    builder.add_edge("adapt_difficulty_node", "ask_next_node")

    # Code -> judge -> review -> advance -> conditional edge
    builder.add_edge("judge_code_node", "review_code_node")
    builder.add_edge("review_code_node", "advance_code_node")
    builder.add_conditional_edges(
        "advance_code_node",
        _route_after_code,
        {
            "next_q": "ask_next_node",
            "finish": "finalize_report",
        },
    )

    # Legacy ASK_BACK -> finalize
    builder.add_edge("ask_back_node", "finalize_report")

    # Shared exits
    builder.add_edge("ask_next_node", "build_turn_commit")
    builder.add_edge("finalize_report", "build_turn_commit")
    builder.add_edge("build_turn_commit", END)

    return builder.compile(checkpointer=checkpointer or get_checkpointer())


_TURN_GRAPH_BUILDERS: dict[str, Any] = {
    "v1": _compile_turn_graph_v1,
    "v2": _compile_turn_graph_v2,
}


def register_turn_graph_version(version: str, builder_fn: Any) -> None:
    """Register an InterviewTurnGraph builder for a specific graph_version."""
    _TURN_GRAPH_BUILDERS[str(version).strip()] = builder_fn


def compile_turn_graph(checkpointer: Any = None, *, graph_version: str | None = None):
    version = str(graph_version or settings.interview_graph_version or "v1").strip()
    builder_fn = _TURN_GRAPH_BUILDERS.get(version)
    if builder_fn is None:
        raise ValueError(f"Unsupported InterviewTurnGraph version: {version}")
    return builder_fn(checkpointer=checkpointer)


def run_interview_turn_graph(
    *,
    engine: Any,
    base_state: InterviewState,
    thread_id: str,
    submission_id: str,
    command_kind: str,
    answer_text: str = "",
    code_payload: dict[str, Any] | None = None,
    graph_version: str | None = None,
    claim_guard=None,
    on_token=None,
    judge_fn=None,
    fault_hook=None,
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Run or resume InterviewTurnGraph pinned to graph_version. Returns (commit_payload, recovered_completed)."""
    graph = compile_turn_graph(graph_version=graph_version)
    ctx = GraphRuntimeContext(
        session_id=base_state.session_id,
        engine=engine,
        base_state=base_state,
        on_token=on_token,
        judge_fn=judge_fn,
        fault_hook=fault_hook,
        claim_guard=claim_guard,
        extra=dict(extra or {}),
    )
    with bind_runtime_context(ctx) as run_token:
        assert_claim_active(ctx)
        config = {"configurable": {"thread_id": thread_id, "run_token": run_token}}
        existing = graph.get_state(config)
        # Crash point #2: graph already completed, DB transaction hadn't committed yet!
        if existing and existing.values and existing.values.get("commit_ready") and not existing.next:
            payload = dict(existing.values["commit_payload"])
            # Replay interviewer message tokens if a streaming client reconnected on recovery.
            if on_token is not None and payload.get("interviewer_message"):
                engine._stream_interviewer_message(payload["interviewer_message"])
            return payload, True
        # Crash point #1: graph failed mid-execution (e.g., parallel sibling failed) -> resume!
        if existing and existing.next:
            out = graph.invoke(None, config=config)
            return dict(out["commit_payload"]), False

        initial: TurnGraphState = {
            "session_id": base_state.session_id,
            "submission_id": submission_id,
            "command_kind": command_kind,
            "answer_text": answer_text,
            "code_payload": dict(code_payload or {}),
            "before_stage": base_state.stage,
            "before_cursor": int(base_state.cursor),
            "before_rounds_used": int(base_state.rounds_used),
        }
        out = graph.invoke(initial, config=config)
        return dict(out["commit_payload"]), False
