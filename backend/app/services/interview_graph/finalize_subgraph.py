"""Shared FinalizeReportSubgraph entered by text, coding, and legacy ASK_BACK flows."""
from __future__ import annotations

import logging
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.prompts.interview import FINAL_REPORT_SYSTEM
from app.schemas.interview import InterviewState
from app.services.interview_graph.checkpointer import StaleClaimError
from app.services.interview_graph.runtime_context import (
    assert_claim_active,
    get_runtime_context,
    maybe_inject_fault,
)
from app.services.interview_graph.tools import (
    RECOMMEND_QUESTIONS_SCHEMA,
    recommend_questions,
)
from app.services.llm.client import invoke_llm_json_with_tools

logger = logging.getLogger(__name__)


class FinalizeSubgraphState(TypedDict, total=False):
    session_id: int
    working_state_patch: dict[str, Any]
    report_prompt: str
    raw_report: dict[str, Any]
    generation_status: str
    final_report: dict[str, Any]


def _reconstruct_state(state: FinalizeSubgraphState, config: RunnableConfig) -> InterviewState:
    ctx = get_runtime_context(config)
    base = ctx.base_state
    if base is None:
        raise RuntimeError("FinalizeReportSubgraph requires base_state in runtime context")
    merged = base.to_dict()
    patch = state.get("working_state_patch") or {}
    merged.update(patch)
    return InterviewState.from_dict(merged)


def _node_prepare_report_input(state: FinalizeSubgraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "finalize:prepare_report_input")
    working = _reconstruct_state(state, config)
    prompt = ctx.engine._report_user(working)
    # Keep large prompt in runtime context so we don't bloat checkpoints with full Q&A + references.
    ctx.extra["report_prompt"] = prompt
    return {"report_prompt": f"len:{len(prompt)}"}


def _node_generate_report_llm(state: FinalizeSubgraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    assert_claim_active(ctx)
    maybe_inject_fault(ctx, "finalize:generate_report_llm")
    from app.observability.node_trace import trace_node

    working = _reconstruct_state(state, config)
    prompt = ctx.extra.get("report_prompt") or ctx.engine._report_user(working)
    with trace_node("finish_interview", session_id=working.session_id):
        try:
            try:
                raw = ctx.engine.llm.chat_json(
                    FINAL_REPORT_SYSTEM,
                    prompt,
                    max_retries=1,
                    timeout=120,
                )
            except TypeError:
                raw = ctx.engine.llm.chat_json(FINAL_REPORT_SYSTEM, prompt)
            gen_status = "success"
        except StaleClaimError:
            raise
        except Exception:
            gen_status = "fallback"
            logger.exception("finish_interview json failed session=%s", working.session_id)
            raw = {
                "summary": "终评模型输出异常，面试过程已保存。可稍后在网页查看本场记录。",
                "overall_score": None,
                "dimension_scores": {},
                "per_question": [],
                "strengths": [],
                "weaknesses": ["终评生成失败"],
                "suggestions": ["请到网页打开本场报告或历史记录。"],
            }
    assert_claim_active(ctx)
    return {"raw_report": raw, "generation_status": gen_status}


def _extract_report_weak_concepts(working: InterviewState, report: dict[str, Any]) -> list[str]:
    concepts: list[str] = []
    seen: set[str] = set()
    for item in report.get("per_question") or []:
        if not isinstance(item, dict):
            continue
        try:
            sc = float(item.get("score") if item.get("score") is not None else 10)
        except (TypeError, ValueError):
            sc = 10.0
        if sc < 7.0:
            topic = str(item.get("topic") or "").split("·")[0].strip()
            if topic and topic not in seen:
                seen.add(topic)
                concepts.append(topic)
            for w in item.get("weaknesses") or []:
                ws = str(w).strip()[:40]
                if ws and ws not in seen and len(concepts) < 6:
                    seen.add(ws)
                    concepts.append(ws)
    for w in report.get("weaknesses") or []:
        ws = str(w).strip()[:40]
        if ws and ws not in seen and len(concepts) < 6:
            seen.add(ws)
            concepts.append(ws)
    return concepts[:6]


def _attach_report_recommendations(
    ctx: Any, working: InterviewState, report: dict[str, Any]
) -> list[dict[str, Any]]:
    weak_concepts = _extract_report_weak_concepts(working, report)
    if not weak_concepts:
        return []

    exclude_ids = {
        str(q.get("canonical_question_id") or q.get("question_id") or q.get("source_id") or q.get("slug") or "")
        for q in (working.plan or [])
    }
    exclude_ids.discard("")
    q_bank = ctx.extra.get("question_bank")

    # Try tool-calling selection when supported; always ground strictly in real tool outputs
    collected: list[dict[str, Any]] = []

    def _bound_recommend(weak_concepts: list[str] | str = (), limit: int = 4) -> dict[str, Any]:
        res = recommend_questions(
            weak_concepts or weak_concepts_default,
            limit=limit,
            include_coding=True,
            exclude_ids=exclude_ids,
            question_bank=q_bank,
        )
        for r in res.get("recommendations") or []:
            if r.get("id") and all(x.get("id") != r.get("id") for x in collected):
                collected.append(r)
        return res

    weak_concepts_default = weak_concepts
    if hasattr(ctx.engine.llm, "chat_json_with_tools"):
        try:
            _out, _trace = invoke_llm_json_with_tools(
                ctx.engine.llm,
                (
                    "你是面试复盘推荐员。请调用 `recommend_questions(weak_concepts)` 为候选人薄弱点检索真实推荐题，"
                    "然后返回 JSON {\"ok\": true}。"
                ),
                f"本场薄弱点：{weak_concepts}",
                tools=[RECOMMEND_QUESTIONS_SCHEMA],
                tool_handlers={"recommend_questions": _bound_recommend},
                max_tool_rounds=1,
                max_tool_calls=1,
                tool_timeout_s=5.0,
            )
        except Exception:  # noqa: BLE001
            logger.debug("finalize recommend_questions tool fallback", exc_info=True)

    if not collected:
        res = recommend_questions(
            weak_concepts,
            limit=4,
            include_coding=True,
            exclude_ids=exclude_ids,
            question_bank=q_bank,
        )
        collected = list(res.get("recommendations") or [])

    return collected[:4]


def _node_sanitize_report(state: FinalizeSubgraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "finalize:sanitize_report")
    working = _reconstruct_state(state, config)
    working.stage = "FINISHED"
    raw = dict(state.get("raw_report") or {})
    gen_status = str(state.get("generation_status") or "unknown")
    try:
        sanitized = ctx.engine._sanitize_report(working, raw)
    except Exception:
        logger.exception("sanitize_report failed session=%s", working.session_id)
        sanitized = raw
    sanitized["generation_status"] = gen_status
    try:
        sanitized["recommended_questions"] = _attach_report_recommendations(ctx, working, sanitized)
    except Exception:  # noqa: BLE001
        logger.debug("attach_report_recommendations failed session=%s", working.session_id, exc_info=True)
        sanitized.setdefault("recommended_questions", [])
    return {"final_report": sanitized}


def build_finalize_subgraph():
    builder = StateGraph(FinalizeSubgraphState)
    builder.add_node("prepare_report_input", _node_prepare_report_input)
    builder.add_node("generate_report_llm", _node_generate_report_llm)
    builder.add_node("sanitize_report", _node_sanitize_report)
    builder.add_edge(START, "prepare_report_input")
    builder.add_edge("prepare_report_input", "generate_report_llm")
    builder.add_edge("generate_report_llm", "sanitize_report")
    builder.add_edge("sanitize_report", END)
    return builder.compile()
