"""CreateInterviewGraph: LangGraph orchestration for async interview creation & planning.

Replaces the monolithic InterviewEngine.create() orchestration with explicit,
checkpointable graph nodes while preserving existing retrieval, GraphRAG, TG,
router, planner, and create-progress trace contracts.
"""
from __future__ import annotations

import hashlib
import logging
import time
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.prompts.interview import OPENING_SYSTEM
from app.schemas.interview import InterviewState
from app.services.interview_graph.checkpointer import get_checkpointer
from app.services.interview_graph.runtime_context import (
    GraphRuntimeContext,
    bind_runtime_context,
    get_runtime_context,
    maybe_inject_fault,
)
from app.services.interview_graph.tools import (
    DIFFICULTY_LEVEL_LABEL,
    QUERY_USER_WEAKNESS_HISTORY_SCHEMA,
    _norm_text,
    lookup_question_by_id,
    parse_reliable_difficulty,
    query_user_weakness_history,
)
from app.services.llm.client import invoke_llm_json_with_tools

logger = logging.getLogger(__name__)


class CreateGraphState(TypedDict, total=False):
    """Minimal serializable state persisted across CreateInterviewGraph supersteps."""

    session_id: int
    total_rounds: int
    mode: str
    interview_type: str
    target_role: str
    target_company: str
    skip_coding: bool
    review_mode: bool

    # Node outputs (recoverable on crash/restart without re-running completed LLM calls)
    opening: str
    roles: list[str]
    company_id: str | None
    company_label: str
    graph_used: bool
    role_hits: list[dict[str, Any]]
    scene_hits: list[dict[str, Any]]
    graph_retrieval_meta: dict[str, Any]
    graph_domain_concept_ids: list[str]
    graph_project_question_ids: list[str]
    graph_general_hits: list[dict[str, Any]]
    retrieved_material: str
    retrieved_questions: list[dict[str, Any]]
    tg_material: list[dict[str, Any]]
    project_chains: list[dict[str, Any]]
    outbox_events: list[dict[str, Any]]
    project_n: int
    ba_gu_n: int
    hr_n: int
    weakness_review_picks: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]
    plan: list[dict[str, Any]]
    per_question: dict[str, Any]
    timings: dict[str, float]
    retrieval_diagnostics: dict[str, Any]
    commit_ready: bool


def _build_working_state(state: CreateGraphState, ctx: GraphRuntimeContext) -> InterviewState:
    extra = ctx.extra
    st = InterviewState(
        session_id=state["session_id"],
        resume_raw=str(extra.get("resume_raw") or ""),
        profile=dict(extra.get("profile") or {}),
        total_rounds=int(state["total_rounds"]),
        target_role=str(state.get("target_role") or "").strip(),
        target_company=str(state.get("target_company") or "").strip(),
        job_description=str(extra.get("job_description") or "").strip()[:4000],
        practice_focus=str(extra.get("practice_focus") or "").strip()[:500],
        skip_coding=bool(state.get("skip_coding", False)),
        review_mode=bool(state.get("review_mode", False)),
        avoid_topics=list(extra.get("avoid_topics") or [])[:80],
    )
    if state.get("opening"):
        st.history.append({"role": "interviewer", "text": state["opening"]})
    if state.get("retrieved_material"):
        st.retrieved_material = state["retrieved_material"]
    if state.get("retrieved_questions"):
        st.retrieved_questions = list(state["retrieved_questions"])
    if state.get("tg_material"):
        st.tg_material = list(state["tg_material"])
    if state.get("project_chains"):
        st.project_chains = list(state["project_chains"])
    if state.get("retrieval_diagnostics"):
        st.retrieval_diagnostics = dict(state["retrieval_diagnostics"])
    if state.get("plan"):
        st.plan = list(state["plan"])
    if state.get("per_question"):
        st.per_question = dict(state["per_question"])
    return st


def _hydrate_engine_attrs(engine: Any, state: CreateGraphState, ctx: GraphRuntimeContext) -> None:
    company_id = state.get("company_id")
    role_hits = list(state.get("role_hits") or [])
    scene_hits = list(state.get("scene_hits") or [])
    engine._bagu_seed = int(state["session_id"])
    engine._enterprise_hits = [
        h for h in (role_hits + scene_hits) if company_id and h.get("company") == company_id
    ]
    engine._company_display = str(state.get("company_label") or "")
    engine._asked_norms = set(ctx.extra.get("asked_norms") or [])
    engine._plan_roles = list(state.get("roles") or [])
    profile = ctx.extra.get("profile") or {}
    skills = [str(s) for s in (profile.get("skills") or [])]
    engine._plan_skills = skills[:6] if engine._plan_roles else skills
    engine._plan_company_id = company_id
    engine._plan_role_explicit = bool(str(state.get("target_role") or "").strip())
    engine._graph_retrieval_meta = dict(state.get("graph_retrieval_meta") or {})
    engine._graph_domain_concept_ids = list(state.get("graph_domain_concept_ids") or [])
    engine._graph_project_question_ids = set(state.get("graph_project_question_ids") or [])
    engine._graph_general_hits = list(state.get("graph_general_hits") or [])
    if state.get("graph_used") and getattr(engine, "_graph_runtime", None) is None:
        try:
            from app.services.graph_retrieval_runtime import GraphRetrievalRuntime

            engine._graph_runtime = GraphRetrievalRuntime(engine.llm)
        except Exception:  # noqa: BLE001
            engine._graph_runtime = None


def _node_load_context(state: CreateGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "create:load_context")
    from app.services.job_roles import (
        company_display_name,
        infer_roles,
        resolve_company_id,
        resolve_target_roles,
    )

    profile = ctx.extra.get("profile") or {}
    target_role = str(state.get("target_role") or "").strip()
    target_company = str(state.get("target_company") or "").strip()
    roles = resolve_target_roles(target_role) if target_role else infer_roles(profile)[:3]
    company_id = resolve_company_id(target_company) if target_company else None
    company_label = (
        company_display_name(company_id or target_company)
        if (company_id or target_company)
        else ""
    )
    return {
        "roles": list(roles or []),
        "company_id": company_id,
        "company_label": company_label,
        "timings": dict(state.get("timings") or {}),
    }


def _node_generate_opening(state: CreateGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "create:generate_opening")
    from app.services.create_timing_log import step as trace_step

    working = _build_working_state(state, ctx)
    t0 = time.perf_counter()
    try:
        opening = ctx.engine.llm.chat_text(OPENING_SYSTEM, ctx.engine._ctx_block(working))
    except Exception as exc:  # noqa: BLE001
        from app.services.session_guard_log import log_guard

        log_guard(state["session_id"], "opening_llm_failed", reason=type(exc).__name__)
        opening = (
            "你好，欢迎参加本次模拟面试。"
            "请先结合简历做一个简短的自我介绍，重点讲技术背景和最想展开的项目。"
        )
    elapsed = time.perf_counter() - t0
    trace_step(state["session_id"], "opening_llm", duration_s=round(elapsed, 2))
    timings = dict(state.get("timings") or {})
    timings["opening_llm_s"] = round(elapsed, 2)
    return {"opening": opening, "timings": timings}


def _node_retrieve_role_and_graph(state: CreateGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "create:retrieve_role_and_graph")
    from app.observability.node_trace import trace_node
    from app.services import knowledge_retrieval as kr
    from app.services.b_lane_query import collect_resume_scenes, collect_resume_skills
    from app.services.create_timing_log import step as trace_step
    from app.services.interviewer_engine.retrieval import EmptyGraphResult
    from app.services.recall_boost import build_recall_boost_terms, recall_boost_context
    from app.services.session_guard_log import log_guard

    working = _build_working_state(state, ctx)
    profile = working.profile or {}
    roles = list(state.get("roles") or [])
    company_id = state.get("company_id")
    company_label = str(state.get("company_label") or "")
    asked_norms = set(ctx.extra.get("asked_norms") or [])
    boost_terms = build_recall_boost_terms(working.job_description, working.practice_focus)
    timings = dict(state.get("timings") or {})
    t_ret0 = time.perf_counter()

    with trace_node("plan_retrieval", session_id=working.session_id), recall_boost_context(boost_terms):
        skills = [str(s) for s in (profile.get("skills") or [])]
        retrieve_skills = skills[:6] if roles else skills
        can_b_lane = bool(collect_resume_scenes(profile) or collect_resume_skills(profile))
        role_limit, scene_limit = kr.planner_material_limits(working.total_rounds)
        if not can_b_lane:
            role_limit = role_limit + scene_limit
            scene_limit = 0
        role_fetch = role_limit + 4
        scene_fetch = (scene_limit + 4) if scene_limit else 0
        role_pool = max(32, role_limit * 2)
        scene_pool = max(32, scene_limit * 2)

        # A-lane: role + optional company
        role_hits: list[dict] = []
        if roles:
            if company_id:
                company_role = kr.retrieve(
                    roles=roles, company=company_id, skills=retrieve_skills, scenes=None,
                    asked_norms=asked_norms, top_n=role_limit, pool_size=role_pool, min_score=20,
                )
                untagged_role = kr.retrieve(
                    roles=roles, company=None, skills=retrieve_skills, scenes=None,
                    asked_norms=asked_norms, top_n=role_limit, pool_size=role_pool, min_score=20,
                )
                role_hits = kr.merge_company_and_untagged(
                    company_role, untagged_role, company=company_id, limit=role_fetch,
                )
            else:
                role_hits = kr.retrieve(
                    roles=roles, company=None, skills=retrieve_skills, scenes=None,
                    asked_norms=asked_norms, top_n=role_fetch, pool_size=role_pool, min_score=20,
                )
            if len(role_hits) < max(6, role_limit // 2):
                more_plain = kr.search_questions(
                    roles=roles, company=None, asked_norms=asked_norms, top_n=role_fetch, min_score=10,
                )
                if company_id:
                    more_co = kr.search_questions(
                        roles=roles, company=company_id, asked_norms=asked_norms, top_n=role_fetch, min_score=10,
                    )
                    role_hits = kr.merge_company_and_untagged(
                        more_co, more_plain, company=company_id, limit=role_fetch, extra=role_hits,
                    )
                else:
                    role_hits = kr.merge_hits(role_hits, more_plain, limit=role_fetch)
            role_hits = kr.sanitize_hits(role_hits, roles=roles, company=company_id, require_role=True)
            t_llm = time.perf_counter()
            role_hits = ctx.engine._filter_hits_by_llm(
                roles, role_hits, session_id=working.session_id, lane="role_filter"
            )
            timings["retrieval_role_llm_filter_s"] = round(time.perf_counter() - t_llm, 2)
            trace_step(
                working.session_id,
                "retrieval_role_filter",
                duration_s=timings["retrieval_role_llm_filter_s"],
                hits=len(role_hits),
            )
        else:
            role_hits = kr.retrieve(
                roles=None, company=company_id, skills=retrieve_skills,
                scenes=collect_resume_scenes(profile) or None,
                asked_norms=asked_norms, top_n=role_fetch, pool_size=role_pool, min_score=30,
            )

        # B-lane: MG/KG GraphRAG (primary) with legacy fallback
        scene_roles = roles if roles else None
        scene_hits: list[dict] = []
        b_scenes: list[str] = []
        b_skills: list[str] = []
        graph_used = False
        graph_meta: dict[str, Any] = {}
        graph_domain_concepts: list[str] = []
        graph_project_qids: list[str] = []
        graph_general_hits: list[dict[str, Any]] = []

        if settings.graph_retrieval_enabled and (profile.get("projects") or []):
            try:
                from app.services.graph_retrieval_runtime import GraphRetrievalRuntime

                t_graph = time.perf_counter()
                graph_runtime = GraphRetrievalRuntime(ctx.engine.llm)

                def graph_progress(step, index, total, fraction):
                    labels = {
                        "graph_seed_resolution": "解析项目场景与知识点",
                        "graph_project_retrieve": "MG/KG 双路召回",
                        "graph_project_rerank": "项目参考题语义排序",
                        "graph_project_done": "项目检索完成",
                    }
                    count = max(1, total)
                    label = labels.get(step, "项目检索")
                    if step != "graph_seed_resolution":
                        label += f"（{min(index + 1, count)}/{count}）"
                    trace_step(
                        working.session_id,
                        step,
                        progress=26 + int(18 * (index + fraction) / count),
                        label=label,
                        project_index=index + 1,
                        total_projects=total,
                    )

                graph_runtime.on_progress = graph_progress
                graph_result = graph_runtime.retrieve_projects(
                    profile,
                    company=company_id,
                    asked_norms=asked_norms,
                    seed=working.session_id,
                    roles=roles,
                    target_role=working.target_role,
                    focus=working.practice_focus,
                    job_description=working.job_description,
                    material_limit=scene_limit or 16,
                )
                scene_hits = list(graph_result.get("hits") or [])
                if not scene_hits:
                    raise EmptyGraphResult("graph returned no eligible project questions")
                if not scene_limit:
                    scene_limit = min(16, max(4, role_limit // 2))
                graph_meta = {k: v for k, v in graph_result.items() if k != "hits"}
                ctx.engine._graph_runtime = graph_runtime
                graph_domain_concepts = list(graph_result.get("domain_concept_ids") or [])
                graph_project_qids = sorted(set(graph_result.get("selected_question_ids") or []))
                graph_general_hits = graph_runtime.retrieve_general(
                    count=4, asked_norms=asked_norms, seed=working.session_id, company=company_id,
                )
                graph_used = True
                g_dur = time.perf_counter() - t_graph
                timings["graph_retrieval_s"] = round(g_dur, 2)
                timings["graph_retrieval_projects_n"] = float(len(graph_result.get("projects") or []))
                timings["graph_retrieval_hits_n"] = float(len(scene_hits))
                trace_step(
                    working.session_id,
                    "graph_retrieval",
                    projects=len(graph_result.get("projects") or []),
                    hits=len(scene_hits),
                    duration_s=round(g_dur, 3),
                )
            except Exception as exc:  # noqa: BLE001
                graph_used = False
                scene_hits = []
                graph_meta = {"error": type(exc).__name__}
                ctx.engine._graph_runtime = None
                log_guard(working.session_id, "graph_retrieval_degraded", reason=type(exc).__name__)

        if not graph_used:
            b_scenes, b_skills = ctx.engine._select_b_lane_query(working, roles, timings=timings)
            b_skill_arg = b_skills or None
            b_scene_arg = b_scenes or None
            if b_scenes or b_skills:
                if company_id:
                    company_scene = kr.retrieve(
                        roles=scene_roles, company=company_id, skills=b_skill_arg, scenes=b_scene_arg,
                        category="project", asked_norms=asked_norms, top_n=scene_limit,
                        pool_size=scene_pool, min_score=28, lane="b",
                    )
                    untagged_scene = kr.retrieve(
                        roles=scene_roles, company=None, skills=b_skill_arg, scenes=b_scene_arg,
                        category="project", asked_norms=asked_norms, top_n=scene_limit,
                        pool_size=scene_pool, min_score=28, lane="b",
                    )
                    scene_hits = kr.merge_company_and_untagged(
                        company_scene, untagged_scene, company=company_id, limit=scene_fetch,
                    )
                else:
                    scene_hits = kr.retrieve(
                        roles=scene_roles, company=None, skills=b_skill_arg, scenes=b_scene_arg,
                        category="project", asked_norms=asked_norms, top_n=scene_fetch,
                        pool_size=scene_pool, min_score=28, lane="b",
                    )
                if len(scene_hits) < max(4, scene_limit // 3):
                    more = kr.search_questions(
                        roles=scene_roles, skills=b_skill_arg, scenes=b_scene_arg, category="project",
                        asked_norms=asked_norms, top_n=scene_fetch, min_score=20, lane="b",
                    )
                    if company_id:
                        more_co = kr.search_questions(
                            roles=scene_roles, company=company_id, skills=b_skill_arg, scenes=b_scene_arg,
                            category="project", asked_norms=asked_norms, top_n=scene_limit, min_score=15, lane="b",
                        )
                        scene_hits = kr.merge_company_and_untagged(
                            more_co, more, company=company_id, limit=scene_fetch, extra=scene_hits,
                        )
                    else:
                        scene_hits = kr.merge_hits(scene_hits, more, limit=scene_fetch)
                if len(scene_hits) < max(4, scene_limit // 3):
                    more2 = kr.search_questions(
                        roles=scene_roles, skills=b_skill_arg, scenes=b_scene_arg,
                        asked_norms=asked_norms, top_n=scene_fetch, min_score=24, lane="b",
                    )
                    scene_hits = kr.merge_hits(scene_hits, more2, limit=scene_fetch)
                scene_hits = kr.sanitize_hits(
                    scene_hits, roles=roles, company=company_id, require_role=bool(roles)
                )
            if roles and scene_hits:
                t_llm = time.perf_counter()
                scene_hits = ctx.engine._filter_hits_by_llm(
                    roles, scene_hits, session_id=working.session_id, lane="scene_filter"
                )
                timings["retrieval_scene_llm_filter_s"] = round(time.perf_counter() - t_llm, 2)
                trace_step(
                    working.session_id,
                    "retrieval_scene_filter",
                    duration_s=timings["retrieval_scene_llm_filter_s"],
                    hits=len(scene_hits),
                )

        retrieved_material = kr.format_dual_hits(
            role_hits,
            scene_hits,
            company=company_id,
            company_label=company_label,
            role_limit=role_limit,
            scene_limit=scene_limit,
        )
        retrieved_questions = ctx.engine._compact_retrieved_questions(role_hits, scene_hits)
        diagnostics = dict(graph_meta)
        diagnostics["backend"] = "mgkg" if graph_used else "legacy"

        timings["retrieval_role_hits_n"] = float(len(role_hits))
        timings["retrieval_scene_hits_n"] = float(len(scene_hits))
        timings["b_lane_skills_n"] = float(len(b_skills))
        timings["b_lane_scenes_n"] = float(len(b_scenes))
        timings["graph_retrieval_enabled"] = 1.0 if graph_used else 0.0
        timings["plan_retrieval_core_s"] = round(time.perf_counter() - t_ret0, 2)

    # Keep bulky raw hit lists compact in checkpoint (strip huge fields, keep essential metadata)
    def _slim_hit(h: dict) -> dict:
        return {
            k: h.get(k)
            for k in (
                "question_id", "canonical_question_id", "question", "company", "roles",
                "business_scene", "tech_scene", "source_file", "graph_project_id",
                "graph_project_name", "graph_direct_scene",
            )
            if k in h
        } | ({"answer": str(h.get("answer") or "")[:400]} if h.get("answer") else {})

    return {
        "graph_used": graph_used,
        "role_hits": [_slim_hit(h) for h in role_hits],
        "scene_hits": [_slim_hit(h) for h in scene_hits],
        "graph_retrieval_meta": graph_meta,
        "graph_domain_concept_ids": graph_domain_concepts,
        "graph_project_question_ids": graph_project_qids,
        "graph_general_hits": [_slim_hit(h) for h in graph_general_hits],
        "retrieved_material": retrieved_material,
        "retrieved_questions": retrieved_questions,
        "retrieval_diagnostics": diagnostics,
        "timings": timings,
    }


def _node_recall_tg_history(state: CreateGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "create:recall_tg_history")
    tg_material: list[dict[str, Any]] = []
    if state.get("graph_used") and settings.tg_retrieval_enabled:
        try:
            from app.services.tg_graph import TraceGraphStore

            tg_store = TraceGraphStore()
            company_id = state.get("company_id")
            for project_meta in (state.get("graph_retrieval_meta") or {}).get("projects") or []:
                scene_ids = list(project_meta.get("scene_ids") or [])
                concept_ids = list(project_meta.get("concept_ids") or [])
                if not scene_ids and not concept_ids:
                    continue
                material = tg_store.retrieve(
                    scene_anchor_ids=scene_ids,
                    concept_anchor_ids=concept_ids,
                    company_scope=company_id,
                    max_depth=settings.tg_max_depth,
                    max_nodes=settings.tg_max_nodes,
                    session_id=state["session_id"],
                )
                if material.get("nodes"):
                    tg_material.append(
                        {
                            "project_id": project_meta.get("project_id"),
                            "project": project_meta.get("project_name") or project_meta.get("project_id"),
                            "scene_anchor_ids": scene_ids,
                            "concept_anchor_ids": concept_ids,
                            "nodes": material["nodes"],
                            "paths": material["paths"],
                            "chains": material.get("chains") or [],
                        }
                    )
        except Exception:  # noqa: BLE001
            logger.debug("tg history recall failed session=%s", state["session_id"], exc_info=True)
    return {"tg_material": tg_material}


def _node_build_project_chains(state: CreateGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "create:build_project_chains")
    from app.services import project_cross as pc
    from app.services.create_timing_log import step as trace_step
    from app.services.recall_boost import build_recall_boost_terms, recall_boost_context
    from app.services.tg_graph import TraceGraphStore

    working = _build_working_state(state, ctx)
    profile = working.profile or {}
    roles = list(state.get("roles") or [])
    company_id = state.get("company_id")
    asked_norms = set(ctx.extra.get("asked_norms") or [])
    boost_terms = build_recall_boost_terms(working.job_description, working.practice_focus)
    graph_used = bool(state.get("graph_used"))
    timings = dict(state.get("timings") or {})

    trace_step(working.session_id, "project_chains", status="started")
    t_chains = time.perf_counter()
    with recall_boost_context(boost_terms):
        chains = pc.build_project_chains(
            ctx.engine.llm,
            profile,
            working.target_role,
            role_ids=roles,
            asked_norms=asked_norms,
            company=company_id,
            session_id=working.session_id,
            **(
                {
                    "project_material": list(state.get("scene_hits") or []),
                    "role_material": list(state.get("role_hits") or []),
                }
                if graph_used
                else {}
            ),
        )

    # Pre-assign deterministic tg_probe_id & build idempotent outbox events so TG ingest
    # happens AFTER the DB commit and never drifts across retries.
    outbox_events: list[dict[str, Any]] = []
    if graph_used and settings.tg_retrieval_enabled and chains:
        project_meta_by_name = {
            str(item.get("project_name") or item.get("project_id")): item
            for item in ((state.get("graph_retrieval_meta") or {}).get("projects") or [])
        }
        for chain in chains:
            project_name = str(chain.get("project") or "")
            meta = project_meta_by_name.get(project_name, {})
            for node in chain.get("chains") or []:
                if not isinstance(node, dict):
                    continue
                cleaned = TraceGraphStore._clean_probe(node)
                if cleaned is not None:
                    node["tg_probe_id"] = TraceGraphStore._probe_key(
                        cleaned["intent"], cleaned["problem"], cleaned["when"]
                    )
            proj_hash = hashlib.sha1(project_name.encode("utf-8")).hexdigest()[:12]
            outbox_events.append(
                {
                    "event_id": f"tg_ingest:{working.session_id}:{proj_hash}",
                    "event_type": "tg_ingest",
                    "payload": {
                        "session_id": working.session_id,
                        "chain": chain,
                        "scene_anchor_ids": list(meta.get("scene_ids") or []),
                        "concept_anchor_ids": list(meta.get("concept_ids") or []),
                        "company_scope": company_id,
                    },
                }
            )

    chain_dur = time.perf_counter() - t_chains
    timings["project_chains_s"] = round(chain_dur, 2)
    timings["project_chains_n"] = float(len(chains or []))
    timings["plan_retrieval_s"] = round(
        float(timings.get("plan_retrieval_core_s") or 0) + chain_dur, 2
    )
    trace_step(
        working.session_id,
        "project_chains",
        duration_s=timings["project_chains_s"],
        chains=len(chains or []),
    )
    trace_step(
        working.session_id,
        "plan_retrieval",
        duration_s=timings["plan_retrieval_s"],
        role_hits=int(timings.get("retrieval_role_hits_n") or 0),
        scene_hits=int(timings.get("retrieval_scene_hits_n") or 0),
        chains=len(chains or []),
        recall_boost_n=len(boost_terms),
    )
    return {
        "project_chains": chains,
        "outbox_events": outbox_events,
        "timings": timings,
    }


def _node_allocate_counts(state: CreateGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "create:allocate_counts")
    from app.services.create_timing_log import step as trace_step

    working = _build_working_state(state, ctx)
    _hydrate_engine_attrs(ctx.engine, state, ctx)
    t_router = time.perf_counter()
    project_n, ba_gu_n, hr_n = ctx.engine._plan_counts(
        working, state["mode"], state["interview_type"]
    )
    dur = round(time.perf_counter() - t_router, 2)
    timings = dict(state.get("timings") or {})
    timings["router_s"] = dur
    trace_step(
        working.session_id,
        "router",
        duration_s=dur,
        project_n=project_n,
        ba_gu_n=ba_gu_n,
        hr_n=hr_n,
    )
    return {
        "project_n": int(project_n),
        "ba_gu_n": int(ba_gu_n),
        "hr_n": int(hr_n),
        "timings": timings,
    }


_WEAKNESS_PLANNER_SYSTEM = """你是面试建场规划助手。
你可以按需调用 `query_user_weakness_history(topic)` 查询当前用户自己已完成的历史面试薄弱题目与扣分点。
规则：
1. 仅当简历项目、技能或目标岗位可能与历史薄弱主题重合时才调用工具；最多查询 2 个关键主题。
2. 工具返回真实历史记录后，结合本场目标岗位和配额，选出最多 2 条最有复练价值的记录：
   - strategy="repeat_original"：直接重做历史原题以验证是否真正补齐短板；
   - strategy="same_concept_variant"：围绕同一薄弱考点换一个更贴合当前岗位的问法。
3. 只能引用工具真实返回的 session_id 与 q_index，严禁编造历史记录；若无匹配记录则返回空数组。

只输出 JSON：
{
  "picks": [
    {
      "session_id": 1,
      "q_index": 2,
      "strategy": "repeat_original | same_concept_variant",
      "variant_question": "仅当 strategy=same_concept_variant 时填写具体问句，否则为空字符串",
      "reason": "一句话说明为什么安排这道复练题"
    }
  ]
}"""


def _node_query_weakness_history(state: CreateGraphState, config: RunnableConfig) -> dict[str, Any]:
    """v2 create node: on-demand query of current user's own finished interview weaknesses."""
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "create:query_weakness_history")

    user_id = ctx.extra.get("user_id")
    db_bind = ctx.extra.get("db_bind")
    project_n = int(state.get("project_n", 0) or 0)
    ba_gu_n = int(state.get("ba_gu_n", 0) or 0)
    if not user_id or db_bind is None or (project_n + ba_gu_n) <= 0:
        return {"weakness_review_picks": [], "tool_trace": []}

    profile = dict(ctx.extra.get("profile") or {})
    skills = [str(x).strip() for x in (profile.get("skills") or []) if str(x).strip()][:10]
    proj_names = [
        str(p.get("name") or "").strip()
        for p in (profile.get("projects") or [])
        if isinstance(p, dict) and str(p.get("name") or "").strip()
    ][:4]
    target_role = str(state.get("target_role") or "").strip()
    practice_focus = str(ctx.extra.get("practice_focus") or "").strip()

    returned_records: dict[tuple[int, int], dict[str, Any]] = {}

    def _bound_query(topic: str = "", limit: int = 4) -> dict[str, Any]:
        res = query_user_weakness_history(
            db_bind,
            user_id=int(user_id),
            topic=topic,
            limit=limit,
            exclude_session_id=int(state["session_id"]),
        )
        for rec in res.get("records") or []:
            key = (int(rec["session_id"]), int(rec["q_index"]))
            returned_records[key] = rec
        return res

    user_prompt = (
        f"目标岗位：{target_role or '未指定'}\n"
        f"简历项目：{', '.join(proj_names) or '无'}\n"
        f"简历技能：{', '.join(skills) or '无'}\n"
        f"本场练习重点：{practice_focus or '无'}\n"
        f"本场配额：project_n={project_n}, ba_gu_n={ba_gu_n}\n"
        "请判断是否有值得复查的历史薄弱主题；如有，调用 `query_user_weakness_history(topic)` 后给出复练建议。"
    )

    try:
        out_json, tool_trace = invoke_llm_json_with_tools(
            ctx.engine.llm,
            _WEAKNESS_PLANNER_SYSTEM,
            user_prompt,
            tools=[QUERY_USER_WEAKNESS_HISTORY_SCHEMA],
            tool_handlers={"query_user_weakness_history": _bound_query},
            max_tool_rounds=1,
            max_tool_calls=2,
            tool_timeout_s=6.0,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("create query_weakness_history failed session=%s err=%s", state["session_id"], str(exc)[:160])
        return {"weakness_review_picks": [], "tool_trace": []}

    verified_picks: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, int]] = set()
    for raw_pick in (out_json or {}).get("picks") or []:
        if not isinstance(raw_pick, dict):
            continue
        try:
            key = (int(raw_pick.get("session_id") or 0), int(raw_pick.get("q_index") or 0))
        except (TypeError, ValueError):
            continue
        rec = returned_records.get(key)
        if rec is None or key in seen_keys:
            continue
        seen_keys.add(key)
        strategy = str(raw_pick.get("strategy") or "repeat_original").strip()
        if strategy not in {"repeat_original", "same_concept_variant"}:
            strategy = "repeat_original"
        variant_q = str(raw_pick.get("variant_question") or "").strip()[:240]
        final_q = variant_q if (strategy == "same_concept_variant" and len(variant_q) >= 8) else str(rec.get("question") or "")
        if not final_q:
            continue
        is_variant = strategy == "same_concept_variant" and len(variant_q) >= 8
        verified_picks.append(
            {
                "category": "project" if rec.get("category") == "project" else "ba_gu",
                "topic": str(rec.get("topic") or "历史薄弱点复练")[:80],
                "question": final_q[:260],
                "source_id": None if is_variant else rec.get("source_id"),
                "rubric": None if is_variant else rec.get("rubric"),
                "reference_answer": None if is_variant else rec.get("reference_answer"),
                "original_company": None if is_variant else rec.get("original_company"),
                "difficulty": None if is_variant else rec.get("difficulty"),
                "difficulty_level": None if is_variant else rec.get("difficulty_level"),
                "weakness_provenance": {
                    "source_session_id": rec["session_id"],
                    "source_q_index": rec["q_index"],
                    "source_started_at": rec.get("started_at"),
                    "source_question": rec.get("question"),
                    "source_score": rec.get("score"),
                    "weaknesses": list(rec.get("weaknesses") or []),
                    "strategy": strategy,
                    "reason": str(raw_pick.get("reason") or "历史薄弱点针对性复练")[:200],
                },
            }
        )
        if len(verified_picks) >= 2:
            break

    if verified_picks:
        for entry in tool_trace:
            if entry.get("tool_name") == "query_user_weakness_history" and entry.get("ok"):
                entry["adopted"] = True

    return {
        "weakness_review_picks": verified_picks,
        "tool_trace": tool_trace,
    }


_DEFAULT_REVIEW_RUBRIC = "6分:基本概念清楚 8分:原理与场景 9分:工程实践与取舍"


def _apply_weakness_picks_to_plan(working: InterviewState, picks: list[dict[str, Any]]) -> None:
    """Weave verified historical weakness review questions into matching slots without leaking old metadata."""
    if not picks or not working.plan:
        return
    existing_norms = {_norm_text(q.get("text")) for q in working.plan if q.get("text")}
    used_indices: set[int] = set()
    for pick in picks:
        target_type = "project" if pick.get("category") == "project" else "ba_gu"
        q_text = str(pick.get("question") or "").strip()
        if not q_text or _norm_text(q_text) in existing_norms:
            continue
        # Prefer replacing the last slot of the same type so earlier primary slots remain intact
        candidates = [
            idx
            for idx, item in enumerate(working.plan)
            if item.get("type") == target_type and idx not in used_indices
        ]
        if not candidates:
            continue
        slot_idx = candidates[-1]
        slot = working.plan[slot_idx]
        new_topic = str(pick.get("topic") or "历史薄弱点复练")[:80]
        new_source_id = str(pick.get("source_id") or "").strip()
        new_rubric = str(pick.get("rubric") or "").strip()
        new_ref = str(pick.get("reference_answer") or "").strip()
        new_company = str(pick.get("original_company") or "").strip()
        new_diff_lvl = parse_reliable_difficulty(pick)

        # Explicitly overwrite/clear ALL question-specific fields so old slot's rubric/bank_answer never leak!
        slot["topic"] = new_topic
        slot["text"] = q_text[:260]
        slot["key_points"] = ""
        slot["rubric"] = new_rubric or _DEFAULT_REVIEW_RUBRIC
        slot["bank_question"] = q_text[:260]
        slot["bank_answer"] = new_ref[:1500]
        slot["original_company"] = new_company
        slot["source_file"] = ""
        slot["from_bank"] = bool(new_source_id)
        if new_source_id:
            slot["source_id"] = new_source_id
            slot["canonical_question_id"] = new_source_id
        else:
            slot.pop("source_id", None)
            slot.pop("canonical_question_id", None)
        if new_diff_lvl is not None:
            slot["difficulty"] = DIFFICULTY_LEVEL_LABEL[new_diff_lvl]
            slot["difficulty_level"] = new_diff_lvl
        else:
            slot.pop("difficulty", None)
            slot.pop("difficulty_level", None)
        slot["weakness_provenance"] = dict(pick.get("weakness_provenance") or {})
        used_indices.add(slot_idx)
        existing_norms.add(_norm_text(q_text))


def _apply_pinned_practice_to_plan(
    working: InterviewState,
    *,
    pinned_question_id: str = "",
    pinned_coding_slug: str = "",
    question_bank: list[dict[str, Any]] | None = None,
) -> None:
    """Honor an explicit recommended question ID or coding slug clicked from Report/Growth."""
    if not working.plan:
        return
    p_qid = str(pinned_question_id or "").strip()
    p_slug = str(pinned_coding_slug or "").strip()

    if p_qid:
        rec = lookup_question_by_id(p_qid, question_bank=question_bank)
        if rec:
            q_text = str(rec.get("question") or "").strip()
            if q_text:
                cat_raw = str(rec.get("category") or "bagu").strip().lower()
                q_type = "project" if cat_raw == "project" else "ba_gu"
                # Prefer first slot of matching type, otherwise first non-coding/non-hr slot
                slot_idx = next(
                    (i for i, item in enumerate(working.plan) if item.get("type") == q_type),
                    next((i for i, item in enumerate(working.plan) if item.get("type") not in {"coding", "hr"}), 0),
                )
                slot = working.plan[slot_idx]
                diff_lvl = parse_reliable_difficulty(rec)
                slot["type"] = q_type
                slot["topic"] = str(rec.get("topic") or q_text[:32])[:80]
                slot["text"] = q_text[:260]
                slot["key_points"] = ""
                slot["rubric"] = str(rec.get("rubric") or _DEFAULT_REVIEW_RUBRIC)
                slot["bank_question"] = q_text[:260]
                slot["bank_answer"] = str(rec.get("answer") or "").strip()[:1500]
                slot["original_company"] = str(rec.get("company") or "").strip()
                slot["source_file"] = str(rec.get("source_file") or "")
                slot["from_bank"] = True
                slot["source_id"] = p_qid
                slot["canonical_question_id"] = p_qid
                slot["pinned_practice"] = True
                if diff_lvl is not None:
                    slot["difficulty"] = DIFFICULTY_LEVEL_LABEL[diff_lvl]
                    slot["difficulty_level"] = diff_lvl
                else:
                    slot.pop("difficulty", None)
                    slot.pop("difficulty_level", None)

    if p_slug:
        from app.services.question_bank import build_problem_view

        prob = build_problem_view(p_slug)
        if prob:
            coding_slot_idx = next(
                (i for i, item in enumerate(working.plan) if item.get("type") == "coding"),
                None,
            )
            coding_item = {
                "qid": "",
                "type": "coding",
                "topic": f"算法 · {prob['title']}（{prob['difficulty']}）",
                "text": f"接下来是一道算法编程题：{prob['title']}，请在右侧编辑器完成并提交。",
                "slug": prob["slug"],
                "difficulty": prob["difficulty"],
                "rubric": "正确性、边界处理、时间与空间复杂度",
                "original_company": "",
                "pinned_practice": True,
            }
            if coding_slot_idx is not None:
                coding_item["qid"] = working.plan[coding_slot_idx].get("qid") or f"q{coding_slot_idx + 1}"
                working.plan[coding_slot_idx] = coding_item
            else:
                # Insert before trailing HR question (or at end) and renumber qids cleanly
                insert_at = next(
                    (i for i, item in enumerate(working.plan) if item.get("type") == "hr"),
                    len(working.plan),
                )
                working.plan.insert(insert_at, coding_item)
                for idx, item in enumerate(working.plan, 1):
                    item["qid"] = f"q{idx}"
                from app.schemas.interview import PerQuestion

                for item in working.plan:
                    working.per_question.setdefault(item["qid"], PerQuestion().to_dict())


def _node_build_question_plan(state: CreateGraphState, config: RunnableConfig) -> dict[str, Any]:
    ctx = get_runtime_context(config)
    maybe_inject_fault(ctx, "create:build_question_plan")
    from app.services.create_timing_log import step as trace_step
    from app.services.recall_boost import build_recall_boost_terms, recall_boost_context

    working = _build_working_state(state, ctx)
    _hydrate_engine_attrs(ctx.engine, state, ctx)
    boost_terms = build_recall_boost_terms(working.job_description, working.practice_focus)
    t_plan = time.perf_counter()
    with recall_boost_context(boost_terms):
        ctx.engine._build_plan(
            working,
            state["mode"],
            int(state.get("project_n", 0)),
            int(state.get("ba_gu_n", 0)),
            int(state.get("hr_n", 0)),
        )
    if state.get("weakness_review_picks"):
        _apply_weakness_picks_to_plan(working, list(state.get("weakness_review_picks") or []))
    if ctx.extra.get("pinned_question_id") or ctx.extra.get("pinned_coding_slug"):
        _apply_pinned_practice_to_plan(
            working,
            pinned_question_id=str(ctx.extra.get("pinned_question_id") or ""),
            pinned_coding_slug=str(ctx.extra.get("pinned_coding_slug") or ""),
            question_bank=ctx.extra.get("question_bank"),
        )
    ctx.engine._annotate_original_company(working)
    dur = round(time.perf_counter() - t_plan, 2)
    timings = dict(state.get("timings") or {})
    timings["build_plan_s"] = dur
    timings["create_total_s"] = round(
        float(timings.get("opening_llm_s") or 0)
        + float(timings.get("plan_retrieval_s") or 0)
        + float(timings.get("router_s") or 0)
        + dur,
        2,
    )
    trace_step(working.session_id, "build_plan", duration_s=dur)
    trace_step(working.session_id, "engine_done", timings=timings)
    return {
        "plan": working.plan,
        "per_question": working.per_question,
        "timings": timings,
        "commit_ready": True,
    }


def _compile_create_graph_v1(checkpointer: Any = None):
    builder = StateGraph(CreateGraphState)
    builder.add_node("load_context", _node_load_context)
    builder.add_node("generate_opening", _node_generate_opening)
    builder.add_node("retrieve_role_and_graph", _node_retrieve_role_and_graph)
    builder.add_node("recall_tg_history", _node_recall_tg_history)
    builder.add_node("build_project_chains", _node_build_project_chains)
    builder.add_node("allocate_counts", _node_allocate_counts)
    builder.add_node("build_question_plan", _node_build_question_plan)

    builder.add_edge(START, "load_context")
    builder.add_edge("load_context", "generate_opening")
    builder.add_edge("generate_opening", "retrieve_role_and_graph")
    builder.add_edge("retrieve_role_and_graph", "recall_tg_history")
    builder.add_edge("recall_tg_history", "build_project_chains")
    builder.add_edge("build_project_chains", "allocate_counts")
    builder.add_edge("allocate_counts", "build_question_plan")
    builder.add_edge("build_question_plan", END)
    return builder.compile(checkpointer=checkpointer or get_checkpointer())


def _compile_create_graph_v2(checkpointer: Any = None):
    builder = StateGraph(CreateGraphState)
    builder.add_node("load_context", _node_load_context)
    builder.add_node("generate_opening", _node_generate_opening)
    builder.add_node("retrieve_role_and_graph", _node_retrieve_role_and_graph)
    builder.add_node("recall_tg_history", _node_recall_tg_history)
    builder.add_node("build_project_chains", _node_build_project_chains)
    builder.add_node("allocate_counts", _node_allocate_counts)
    builder.add_node("query_weakness_history", _node_query_weakness_history)
    builder.add_node("build_question_plan", _node_build_question_plan)

    builder.add_edge(START, "load_context")
    builder.add_edge("load_context", "generate_opening")
    builder.add_edge("generate_opening", "retrieve_role_and_graph")
    builder.add_edge("retrieve_role_and_graph", "recall_tg_history")
    builder.add_edge("recall_tg_history", "build_project_chains")
    builder.add_edge("build_project_chains", "allocate_counts")
    builder.add_edge("allocate_counts", "query_weakness_history")
    builder.add_edge("query_weakness_history", "build_question_plan")
    builder.add_edge("build_question_plan", END)
    return builder.compile(checkpointer=checkpointer or get_checkpointer())


_CREATE_GRAPH_BUILDERS: dict[str, Any] = {
    "v1": _compile_create_graph_v1,
    "v2": _compile_create_graph_v2,
}


def register_create_graph_version(version: str, builder_fn: Any) -> None:
    """Register a CreateInterviewGraph builder for a specific graph_version."""
    _CREATE_GRAPH_BUILDERS[str(version).strip()] = builder_fn


def compile_create_graph(checkpointer: Any = None, *, graph_version: str | None = None):
    version = str(graph_version or settings.interview_graph_version or "v1").strip()
    builder_fn = _CREATE_GRAPH_BUILDERS.get(version)
    if builder_fn is None:
        raise ValueError(f"Unsupported CreateInterviewGraph version: {version}")
    return builder_fn(checkpointer=checkpointer)


def run_create_interview_graph(
    *,
    engine: Any,
    thread_id: str,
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
    graph_version: str | None = None,
    user_id: int | None = None,
    db_bind: Any = None,
    pinned_question_id: str = "",
    pinned_coding_slug: str = "",
    question_bank: list[dict[str, Any]] | None = None,
    fault_hook=None,
) -> tuple[InterviewState, str, list[dict[str, Any]]]:
    """Execute or resume CreateInterviewGraph under thread_id and return (state, opening, outbox)."""
    graph = compile_create_graph(graph_version=graph_version)
    ctx = GraphRuntimeContext(
        session_id=session_id,
        engine=engine,
        fault_hook=fault_hook,
        extra={
            "resume_raw": resume_raw,
            "profile": profile,
            "job_description": job_description,
            "practice_focus": practice_focus,
            "avoid_topics": list(avoid_topics or []),
            "asked_norms": set(asked_norms or []),
            "user_id": user_id,
            "db_bind": db_bind,
            "pinned_question_id": str(pinned_question_id or "").strip(),
            "pinned_coding_slug": str(pinned_coding_slug or "").strip(),
            "question_bank": question_bank,
        },
    )
    with bind_runtime_context(ctx) as run_token:
        config = {"configurable": {"thread_id": thread_id, "run_token": run_token}}
        existing = graph.get_state(config)
        if existing and existing.values and existing.values.get("commit_ready") and not existing.next:
            out = existing.values
        elif existing and existing.next:
            out = graph.invoke(None, config=config)
        else:
            initial: CreateGraphState = {
                "session_id": session_id,
                "total_rounds": int(total_rounds),
                "mode": mode,
                "interview_type": interview_type,
                "target_role": target_role.strip(),
                "target_company": target_company.strip(),
                "skip_coding": bool(skip_coding),
                "review_mode": bool(review_mode),
            }
            out = graph.invoke(initial, config=config)

    final_state = _build_working_state(out, ctx)
    final_state.create_timings = dict(out.get("timings") or {})
    if out.get("tool_trace"):
        final_state.tool_audit = list(out.get("tool_trace") or [])
    return final_state, str(out.get("opening") or ""), list(out.get("outbox_events") or [])
