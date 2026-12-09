"""Read-only LangGraph & report-review tool suite with strict server-side validation.

All tools are strictly read-only, never mutate database or graph state, enforce
authenticated user ownership on historical/session data, and return traceable
source IDs from real question banks and persisted interview records.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import urlencode

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Answer, InterviewSession, Question, ScoreReport

logger = logging.getLogger(__name__)

# Reliable difficulty mapping (explicit metadata ONLY — never fabricated for unlabelled banks).
_DIFFICULTY_MAP: dict[str, int] = {
    "1": 1,
    "l1": 1,
    "easy": 1,
    "basic": 1,
    "junior": 1,
    "初级": 1,
    "简单": 1,
    "基础": 1,
    "入门": 1,
    "2": 2,
    "l2": 2,
    "medium": 2,
    "intermediate": 2,
    "mid": 2,
    "中级": 2,
    "中等": 2,
    "进阶": 2,
    "3": 3,
    "l3": 3,
    "hard": 3,
    "advanced": 3,
    "senior": 3,
    "高级": 3,
    "困难": 3,
    "深入": 3,
}

DIFFICULTY_LEVEL_LABEL: dict[int, str] = {
    1: "Easy",
    2: "Medium",
    3: "Hard",
}


def _norm_text(text: object) -> str:
    return re.sub(r"\W+", "", str(text or "").casefold())


def _tokenize(text: object) -> list[str]:
    raw = str(text or "").casefold()
    # Extract ASCII identifiers and 2+ char Chinese spans
    ascii_toks = re.findall(r"[a-z0-9_+#.-]{2,}", raw)
    zh_chunks = re.findall(r"[\u4e00-\u9fff]{2,}", raw)
    tokens: list[str] = []
    seen: set[str] = set()
    for t in ascii_toks + zh_chunks:
        if t not in seen:
            seen.add(t)
            tokens.append(t)
        # Also add 2-char bigrams for long Chinese phrases so queries match sub-concepts
        if len(t) >= 4 and re.fullmatch(r"[\u4e00-\u9fff]+", t):
            for i in range(len(t) - 1):
                bg = t[i : i + 2]
                if bg not in seen:
                    seen.add(bg)
                    tokens.append(bg)
    return tokens[:32]


def parse_reliable_difficulty(question_obj: Mapping[str, Any] | None) -> int | None:
    """Parse an explicit, reliable difficulty label (1=Easy, 2=Medium, 3=Hard).

    Returns None whenever a question lacks an explicit comparable difficulty label.
    Never guesses or fabricates difficulty from text length or heuristics.
    """
    if not isinstance(question_obj, Mapping):
        return None
    for key in ("difficulty_level", "difficulty", "level"):
        val = question_obj.get(key)
        if val is None or isinstance(val, bool):
            continue
        if isinstance(val, int) and val in (1, 2, 3):
            return val
        norm = str(val).strip().lower()
        if norm in _DIFFICULTY_MAP:
            return _DIFFICULTY_MAP[norm]
    return None


def _question_source_id(q: Mapping[str, Any]) -> str:
    for key in ("canonical_question_id", "question_id", "source_id", "id"):
        val = str(q.get(key) or "").strip()
        if val:
            return val
    return ""


def _load_text_bank() -> list[dict[str, Any]]:
    from app.services.knowledge_retrieval import load_questions

    return list(load_questions() or [])


def _score_query_match(q: Mapping[str, Any], query_tokens: list[str], raw_query: str) -> float:
    q_text = str(q.get("question") or "").strip()
    if not q_text:
        return 0.0
    ans_text = str(q.get("answer") or "")
    concepts = [str(x) for x in (q.get("tech_scene") or []) + (q.get("business_scene") or [])]
    blob = f"{q_text} {' '.join(concepts)} {ans_text[:400]}".casefold()
    score = 0.0
    rq = raw_query.strip().casefold()
    if rq and len(rq) >= 2 and rq in q_text.casefold():
        score += 12.0
    for tok in query_tokens:
        if tok in q_text.casefold():
            score += 4.0
        elif any(tok in c.casefold() for c in concepts):
            score += 3.0
        elif tok in blob:
            score += 1.5
    if score <= 0:
        return 0.0
    # Slight preference for questions with stored reference answers and newer eras
    if ans_text.strip():
        score += 1.0
    era = str(q.get("era") or "")
    if era >= "2025":
        score += 1.0
    elif era >= "2023":
        score += 0.5
    return score


# =====================================================================
# 1. Follow-up retrieval tool: search_interview_questions(query)
# =====================================================================

SEARCH_INTERVIEW_QUESTIONS_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_interview_questions",
        "description": (
            "当候选人在本轮回答中提到新的技术点、组件、框架或工程方案，需要补充追问素材时，"
            "检索真实面试题库与 MG/KG 知识图谱，返回少量候选题、相关知识点与真实来源 ID。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "要补充检索的新技术点、机制或问题关键词（简洁中文/英文词组）",
                },
                "limit": {
                    "type": "integer",
                    "description": "返回候选题数量（1-5，默认 4）",
                },
            },
            "required": ["query"],
        },
    },
}


def search_interview_questions(
    query: str,
    *,
    limit: int = 4,
    role_hint: str = "",
    company_hint: str = "",
    exclude_ids: Iterable[str] = (),
    exclude_norms: Iterable[str] = (),
    question_bank: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Search real question bank / MG-KG for follow-up candidates with real source IDs."""
    q_str = str(query or "").strip()[:160]
    if not q_str:
        return {"query": "", "items": [], "error": "empty_query"}
    lim = max(1, min(int(limit or 4), 5))
    tokens = _tokenize(q_str)
    if not tokens:
        tokens = [q_str.casefold()]

    ex_ids = {str(x).strip() for x in exclude_ids if str(x).strip()}
    ex_norms = {_norm_text(x) for x in exclude_norms if _norm_text(x)}
    bank = question_bank if question_bank is not None else _load_text_bank()

    scored: list[tuple[float, dict[str, Any]]] = []
    for item in bank:
        sid = _question_source_id(item)
        if not sid or sid in ex_ids:
            continue
        q_norm = _norm_text(item.get("question"))
        if not q_norm or q_norm in ex_norms:
            continue
        sc = _score_query_match(item, tokens, q_str)
        if sc <= 0:
            continue
        if role_hint and role_hint in (item.get("roles") or []):
            sc += 1.5
        if company_hint and str(item.get("company") or "") == company_hint:
            sc += 1.0
        scored.append((sc, item))

    scored.sort(key=lambda pair: (-pair[0], _question_source_id(pair[1])))
    out_items: list[dict[str, Any]] = []
    seen_norms: set[str] = set()
    for _sc, item in scored:
        qn = _norm_text(item.get("question"))
        if qn in seen_norms:
            continue
        seen_norms.add(qn)
        sid = _question_source_id(item)
        ans = str(item.get("answer") or "").strip()
        concepts = sorted(
            {
                str(x).strip()
                for x in list(item.get("tech_scene") or []) + list(item.get("business_scene") or [])
                if str(x).strip()
            }
        )[:5]
        out_items.append(
            {
                "source_id": sid,
                "question": str(item.get("question") or "").strip()[:260],
                "category": str(item.get("category") or "bagu"),
                "concepts": concepts,
                "company": str(item.get("company") or ""),
                "has_answer": bool(ans),
                "reference_excerpt": ans[:260] if ans else "",
            }
        )
        if len(out_items) >= lim:
            break

    return {"query": q_str, "items": out_items}


# =====================================================================
# 2. Adaptive difficulty tools: fetch_harder_question / fetch_easier_question
# =====================================================================

FETCH_HARDER_QUESTION_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "fetch_harder_question",
        "description": (
            "当候选人连续高分且下一道主问允许升难时，按知识点检索同题型、带可靠更高难度标签的候选题。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "concept": {
                    "type": "string",
                    "description": "目标知识点或考察概念",
                },
                "exclude_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "需要排除的题目 ID 列表（服务端会自动补全已问与计划中的题目）",
                },
            },
            "required": ["concept"],
        },
    },
}

FETCH_EASIER_QUESTION_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "fetch_easier_question",
        "description": (
            "当候选人连续低分且下一道主问允许降难时，按知识点检索同题型、带可靠更低难度标签的候选题。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "concept": {
                    "type": "string",
                    "description": "目标知识点或考察概念",
                },
                "exclude_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "需要排除的题目 ID 列表（服务端会自动补全已问与计划中的题目）",
                },
            },
            "required": ["concept"],
        },
    },
}


def _fetch_adapted_question(
    *,
    direction: str,  # "harder" | "easier"
    concept: str,
    exclude_ids: Iterable[str] = (),
    server_exclude_ids: Iterable[str] = (),
    server_exclude_norms: Iterable[str] = (),
    expected_category: str = "ba_gu",
    current_difficulty: int | None = None,
    limit: int = 4,
    question_bank: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Strictly fetch same-category questions with verified reliable difficulty in target direction."""
    if expected_category not in {"ba_gu", "project"}:
        return {"direction": direction, "candidates": [], "reason": "non_adaptable_question_type"}
    if current_difficulty not in (1, 2, 3):
        return {"direction": direction, "candidates": [], "reason": "missing_reliable_difficulty_label"}
    if direction == "harder" and current_difficulty >= 3:
        return {"direction": direction, "candidates": [], "reason": "already_max_difficulty"}
    if direction == "easier" and current_difficulty <= 1:
        return {"direction": direction, "candidates": [], "reason": "already_min_difficulty"}

    concept_str = str(concept or "").strip()[:120]
    tokens = _tokenize(concept_str)
    all_ex_ids = {str(x).strip() for x in list(exclude_ids or []) + list(server_exclude_ids or []) if str(x).strip()}
    all_ex_norms = {_norm_text(x) for x in (server_exclude_norms or []) if _norm_text(x)}
    bank = question_bank if question_bank is not None else _load_text_bank()

    # Map plan types to bank category
    valid_bank_cats = {"bagu", "ba_gu"} if expected_category in {"ba_gu", "bagu"} else {"project"}

    scored: list[tuple[float, dict[str, Any], int]] = []
    labelled_total = 0
    for item in bank:
        cat = str(item.get("category") or item.get("type") or "").strip().lower()
        if cat not in valid_bank_cats:
            continue
        diff_lvl = parse_reliable_difficulty(item)
        if diff_lvl is None:
            continue
        labelled_total += 1
        if direction == "harder" and diff_lvl <= current_difficulty:
            continue
        if direction == "easier" and diff_lvl >= current_difficulty:
            continue
        sid = _question_source_id(item)
        if not sid or sid in all_ex_ids:
            continue
        q_norm = _norm_text(item.get("question") or item.get("text"))
        if not q_norm or q_norm in all_ex_norms:
            continue
        sc = _score_query_match(item, tokens, concept_str) if tokens else 1.0
        if sc <= 0:
            continue
        # Prefer closest adjacent difficulty step (e.g. 1->2 over 1->3)
        step_dist = abs(diff_lvl - current_difficulty)
        sc += 2.0 if step_dist == 1 else 0.5
        scored.append((sc, item, diff_lvl))

    if labelled_total == 0:
        return {
            "direction": direction,
            "concept": concept_str,
            "candidates": [],
            "reason": "bank_has_no_reliable_difficulty_labels",
        }

    scored.sort(key=lambda triple: (-triple[0], _question_source_id(triple[1])))
    candidates: list[dict[str, Any]] = []
    for _sc, item, diff_lvl in scored[: max(1, min(limit, 5))]:
        sid = _question_source_id(item)
        q_text = str(item.get("question") or item.get("text") or "").strip()
        ans = str(item.get("answer") or item.get("bank_answer") or "").strip()
        candidates.append(
            {
                "source_id": sid,
                "question": q_text[:300],
                "topic": str(item.get("topic") or concept_str or q_text[:40])[:80],
                "category": "ba_gu" if expected_category in {"ba_gu", "bagu"} else "project",
                "difficulty": DIFFICULTY_LEVEL_LABEL[diff_lvl],
                "difficulty_level": diff_lvl,
                "rubric": str(item.get("rubric") or "6分:基本概念 8分:原理与场景 9分:边界权衡与工程落地"),
                "reference_answer": ans[:1500],
                "company": str(item.get("company") or ""),
            }
        )

    return {
        "direction": direction,
        "concept": concept_str,
        "candidates": candidates,
        "reason": "" if candidates else "no_matching_candidate_in_direction",
    }


def fetch_harder_question(
    concept: str,
    exclude_ids: list[str] | None = None,
    *,
    server_exclude_ids: Iterable[str] = (),
    server_exclude_norms: Iterable[str] = (),
    expected_category: str = "ba_gu",
    current_difficulty: int | None = None,
    question_bank: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return _fetch_adapted_question(
        direction="harder",
        concept=concept,
        exclude_ids=exclude_ids or [],
        server_exclude_ids=server_exclude_ids,
        server_exclude_norms=server_exclude_norms,
        expected_category=expected_category,
        current_difficulty=current_difficulty,
        question_bank=question_bank,
    )


def fetch_easier_question(
    concept: str,
    exclude_ids: list[str] | None = None,
    *,
    server_exclude_ids: Iterable[str] = (),
    server_exclude_norms: Iterable[str] = (),
    expected_category: str = "ba_gu",
    current_difficulty: int | None = None,
    question_bank: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return _fetch_adapted_question(
        direction="easier",
        concept=concept,
        exclude_ids=exclude_ids or [],
        server_exclude_ids=server_exclude_ids,
        server_exclude_norms=server_exclude_norms,
        expected_category=expected_category,
        current_difficulty=current_difficulty,
        question_bank=question_bank,
    )


# =====================================================================
# 3. Create-time historical weakness tool: query_user_weakness_history(topic)
# =====================================================================

QUERY_USER_WEAKNESS_HISTORY_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "query_user_weakness_history",
        "description": (
            "查询当前登录用户自己已完成历史面试中的薄弱题目与扣分点，用于建场时安排针对性复练。"
            "仅需提供查询主题，用户身份由服务端自动限定。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": "要查询的技术主题、项目关键词或岗位考察点（例如 Redis缓存、RAG检索、分布式锁）",
                },
                "limit": {
                    "type": "integer",
                    "description": "返回记录数上限（1-5，默认 4）",
                },
            },
            "required": ["topic"],
        },
    },
}


def query_user_weakness_history(
    db_or_bind: Any,
    *,
    user_id: int,
    topic: str,
    limit: int = 4,
    exclude_session_id: int | None = None,
) -> dict[str, Any]:
    """Read-only lookup of authenticated user's own finished interviews for matching weaknesses."""
    topic_str = str(topic or "").strip()[:120]
    if not topic_str:
        return {"topic": "", "records": []}
    lim = max(1, min(int(limit or 4), 5))
    tokens = _tokenize(topic_str)
    if not tokens:
        tokens = [topic_str.casefold()]

    close_after = False
    if isinstance(db_or_bind, Session):
        db = db_or_bind
    else:
        from sqlalchemy.orm import sessionmaker

        db = sessionmaker(bind=db_or_bind, autoflush=False, expire_on_commit=False)()
        close_after = True

    try:
        stmt = (
            select(InterviewSession)
            .where(
                InterviewSession.user_id == int(user_id),
                InterviewSession.status == "finished",
            )
            .order_by(InterviewSession.started_at.desc())
            .limit(30)
        )
        sessions = list(db.scalars(stmt).all())
        if exclude_session_id is not None:
            sessions = [s for s in sessions if s.id != exclude_session_id]
        if not sessions:
            return {"topic": topic_str, "records": []}

        reports = {
            r.session_id: r
            for r in db.scalars(
                select(ScoreReport).where(ScoreReport.session_id.in_([s.id for s in sessions]))
            ).all()
        }

        matches: list[tuple[float, dict[str, Any]]] = []
        for s in sessions:
            rep_row = reports.get(s.id)
            report: dict[str, Any] = {}
            if rep_row and rep_row.report_json:
                try:
                    parsed = json.loads(rep_row.report_json)
                    if isinstance(parsed, dict):
                        report = parsed
                except json.JSONDecodeError:
                    report = {}
            state_data: dict[str, Any] = {}
            if s.state_json:
                try:
                    parsed_st = json.loads(s.state_json)
                    if isinstance(parsed_st, dict):
                        state_data = parsed_st
                except json.JSONDecodeError:
                    state_data = {}

            plan = state_data.get("plan") or []
            per_q_state = state_data.get("per_question") or {}
            per_q_report = report.get("per_question") or []

            # Prefer state plan + per_question (exact main-question index & source_id), enriched with report
            if plan and isinstance(plan, list):
                for idx, pq_plan in enumerate(plan, 1):
                    if not isinstance(pq_plan, dict):
                        continue
                    q_type = str(pq_plan.get("type") or "")
                    if q_type == "hr":
                        continue
                    qid = str(pq_plan.get("qid") or f"q{idx}")
                    pq_st = per_q_state.get(qid) if isinstance(per_q_state, dict) else {}
                    pq_st = pq_st if isinstance(pq_st, dict) else {}
                    raw_score = pq_st.get("score")
                    score_f = None
                    try:
                        if raw_score is not None:
                            score_f = float(raw_score)
                    except (TypeError, ValueError):
                        score_f = None
                    weaknesses = [str(w).strip() for w in (pq_st.get("weaknesses") or []) if str(w).strip()]
                    if score_f is not None and score_f >= 7.5 and not weaknesses:
                        continue
                    q_text = str(pq_plan.get("text") or pq_plan.get("topic") or "").strip()
                    q_topic = str(pq_plan.get("topic") or "").strip()
                    blob = f"{q_topic} {q_text} {' '.join(weaknesses)} {s.target_role or ''}".casefold()
                    hit_score = sum(3.0 for tok in tokens if tok in blob)
                    if topic_str.casefold() in blob:
                        hit_score += 5.0
                    if hit_score <= 0:
                        continue
                    if score_f is not None and score_f <= 5.0:
                        hit_score += 2.5
                    elif score_f is not None and score_f <= 6.5:
                        hit_score += 1.5
                    turns = pq_st.get("turns") if isinstance(pq_st.get("turns"), list) else []
                    main_turn = turns[0] if turns and isinstance(turns[0], dict) else {}
                    hist_ref = (
                        str(main_turn.get("reference_answer") or "").strip()
                        or str(pq_plan.get("bank_answer") or "").strip()
                    )
                    hist_rubric = str(pq_plan.get("rubric") or "").strip()
                    hist_diff = parse_reliable_difficulty(pq_plan)
                    matches.append(
                        (
                            hit_score,
                            {
                                "session_id": s.id,
                                "started_at": s.started_at.isoformat() if s.started_at else None,
                                "q_index": idx,
                                "qid": qid,
                                "category": q_type or "ba_gu",
                                "topic": q_topic[:80],
                                "question": q_text[:260],
                                "source_id": _question_source_id(pq_plan) or None,
                                "rubric": hist_rubric or None,
                                "reference_answer": hist_ref[:1500] or None,
                                "original_company": str(pq_plan.get("original_company") or "").strip() or None,
                                "difficulty": DIFFICULTY_LEVEL_LABEL[hist_diff] if hist_diff is not None else None,
                                "difficulty_level": hist_diff,
                                "score": score_f,
                                "weaknesses": weaknesses[:4],
                            },
                        )
                    )
            elif isinstance(per_q_report, list):
                # Fallback for older reports without state_json plan
                for idx, rq in enumerate(per_q_report, 1):
                    if not isinstance(rq, dict) or rq.get("is_followup"):
                        continue
                    raw_score = rq.get("score")
                    score_f = None
                    try:
                        if raw_score is not None:
                            score_f = float(raw_score)
                    except (TypeError, ValueError):
                        score_f = None
                    weaknesses = [str(w).strip() for w in (rq.get("weaknesses") or []) if str(w).strip()]
                    if score_f is not None and score_f >= 7.5 and not weaknesses:
                        continue
                    q_text = str(rq.get("question") or "").strip()
                    q_topic = str(rq.get("topic") or "").strip()
                    blob = f"{q_topic} {q_text} {' '.join(weaknesses)}".casefold()
                    hit_score = sum(3.0 for tok in tokens if tok in blob)
                    if hit_score <= 0:
                        continue
                    matches.append(
                        (
                            hit_score,
                            {
                                "session_id": s.id,
                                "started_at": s.started_at.isoformat() if s.started_at else None,
                                "q_index": idx,
                                "qid": f"q{idx}",
                                "category": "ba_gu",
                                "topic": q_topic[:80],
                                "question": q_text[:260],
                                "source_id": None,
                                "rubric": None,
                                "reference_answer": str(rq.get("reference_answer") or "").strip()[:1500] or None,
                                "original_company": str(rq.get("original_company") or "").strip() or None,
                                "difficulty": None,
                                "difficulty_level": None,
                                "score": score_f,
                                "weaknesses": weaknesses[:4],
                            },
                        )
                    )

        matches.sort(key=lambda pair: (-pair[0], -(pair[1].get("session_id") or 0)))
        deduped: list[dict[str, Any]] = []
        seen_q: set[str] = set()
        for _sc, rec in matches:
            key = _norm_text(rec.get("question") or rec.get("topic"))
            if not key or key in seen_q:
                continue
            seen_q.add(key)
            deduped.append(rec)
            if len(deduped) >= lim:
                break
        return {"topic": topic_str, "records": deduped}
    finally:
        if close_after:
            db.close()


# =====================================================================
# 4. Recommendation tool: recommend_questions(weak_concepts)
# =====================================================================

RECOMMEND_QUESTIONS_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "recommend_questions",
        "description": (
            "根据薄弱知识点列表，从真实文本题库（MG/KG）与算法题库中推荐少量针对性练习题，"
            "返回真实题目 ID 或算法 slug、标题、推荐理由与可点击练习入口。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "weak_concepts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "薄弱知识点或失分方向列表（1-6 项）",
                },
                "limit": {
                    "type": "integer",
                    "description": "推荐数量（1-6，默认 4）",
                },
            },
            "required": ["weak_concepts"],
        },
    },
}


def lookup_question_by_id(
    question_id: str,
    *,
    question_bank: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Resolve a real text question record from the question bank by stable ID."""
    target = str(question_id or "").strip()
    if not target:
        return None
    bank = question_bank if question_bank is not None else _load_text_bank()
    for item in bank:
        if target in {
            str(item.get("canonical_question_id") or "").strip(),
            str(item.get("question_id") or "").strip(),
            str(item.get("source_id") or "").strip(),
            str(item.get("id") or "").strip(),
        }:
            return dict(item)
    return None


def _build_practice_entry_url(
    *,
    mode: str,
    interview_type: str,
    focus: str,
    from_label: str,
    question_id: str = "",
    coding_slug: str = "",
) -> str:
    params: dict[str, str] = {
        "mode": mode,
        "type": interview_type,
        "focus": focus[:300],
        "from": from_label[:80],
    }
    if question_id:
        params["question_id"] = question_id[:128]
    if coding_slug:
        params["coding_slug"] = coding_slug[:128]
    return "/interview/new?" + urlencode(params)


def recommend_questions(
    weak_concepts: list[str] | str,
    *,
    limit: int = 4,
    include_coding: bool = True,
    exclude_ids: Iterable[str] = (),
    question_bank: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Recommend verifiable text & coding practice questions with clickable entry URLs."""
    if isinstance(weak_concepts, str):
        concepts = [c.strip() for c in re.split(r"[,，;；\n]+", weak_concepts) if c.strip()]
    else:
        concepts = [str(c).strip() for c in (weak_concepts or []) if str(c).strip()]
    concepts = concepts[:6]
    if not concepts:
        return {"weak_concepts": [], "recommendations": []}

    lim = max(1, min(int(limit or 4), 6))
    ex_ids = {str(x).strip() for x in exclude_ids if str(x).strip()}
    recs: list[dict[str, Any]] = []
    seen_ids: set[str] = set(ex_ids)

    # 1. Check coding bank first when any concept mentions algorithm/code/complexity/data-structure
    algo_keywords = (
        "算法", "编码", "代码", "手撕", "复杂度", "链表", "树", "图", "动态规划",
        "哈希", "双指针", "滑动窗口", "二分", "排序", "leetcode", "coding", "数组", "栈", "队列",
    )
    wants_coding = include_coding and any(
        any(kw in c.casefold() for kw in algo_keywords) for c in concepts
    )
    if include_coding:
        try:
            from app.services.question_bank import _load_hot100, load_problem_definitions

            defs = load_problem_definitions()
            hot100 = [x for x in _load_hot100() if x.get("slug") in defs]
            coding_scored: list[tuple[float, dict[str, Any], str]] = []
            for prob in hot100:
                slug = str(prob.get("slug") or "")
                if not slug or slug in seen_ids:
                    continue
                tags = [str(t) for t in (prob.get("tags_cn") or [])]
                title = str(prob.get("title_cn") or slug)
                blob = f"{title} {slug} {' '.join(tags)}".casefold()
                best_sc = 0.0
                best_concept = concepts[0]
                for c in concepts:
                    toks = _tokenize(c)
                    sc = sum(3.0 for t in toks if t in blob)
                    if any(kw in c.casefold() for kw in algo_keywords):
                        sc += 2.0
                    if sc > best_sc:
                        best_sc = sc
                        best_concept = c
                if best_sc > 0:
                    coding_scored.append((best_sc, prob, best_concept))
            coding_scored.sort(key=lambda x: (-x[0], str(x[1].get("slug"))))
            coding_quota = 2 if wants_coding else (1 if coding_scored and coding_scored[0][0] >= 3.0 else 0)
            for _sc, prob, matched_c in coding_scored[:coding_quota]:
                slug = str(prob["slug"])
                title = str(prob.get("title_cn") or slug)
                diff = str(prob.get("difficulty") or "")
                seen_ids.add(slug)
                recs.append(
                    {
                        "kind": "coding",
                        "id": slug,
                        "slug": slug,
                        "title": f"{title}（{diff}）" if diff else title,
                        "category": "coding",
                        "difficulty": diff or None,
                        "company": "",
                        "matched_concept": matched_c[:60],
                        "reason": f"针对薄弱项「{matched_c[:40]}」，练习经典算法题「{title}」以巩固边界处理与复杂度分析。",
                        "entry_url": _build_practice_entry_url(
                            mode="full",
                            interview_type="full",
                            focus=f"算法薄弱项复练：{matched_c[:60]}（重点练习 {title} 同类思路与复杂度分析）",
                            from_label=f"推荐题：{title}",
                            coding_slug=slug,
                        ),
                        "has_reference_answer": True,
                        "reference_excerpt": "",
                    }
                )
        except Exception:  # noqa: BLE001
            logger.debug("recommend_questions coding bank lookup failed", exc_info=True)

    # 2. Text / MG-KG bank recommendations across concepts
    bank = question_bank if question_bank is not None else _load_text_bank()
    text_quota = max(0, lim - len(recs))
    if text_quota > 0 and bank:
        per_concept_candidates: list[tuple[float, dict[str, Any], str]] = []
        for c in concepts:
            res = search_interview_questions(
                c,
                limit=3,
                exclude_ids=seen_ids,
                question_bank=bank,
            )
            for idx, item in enumerate(res.get("items") or []):
                per_concept_candidates.append((10.0 - idx, item, c))
        seen_norms: set[str] = set()
        for _sc, item, matched_c in per_concept_candidates:
            sid = str(item.get("source_id") or "")
            qn = _norm_text(item.get("question"))
            if not sid or sid in seen_ids or qn in seen_norms:
                continue
            seen_ids.add(sid)
            seen_norms.add(qn)
            cat_raw = str(item.get("category") or "bagu").lower()
            interview_type = "project" if cat_raw == "project" else "ba_gu"
            q_title = str(item.get("question") or "").strip()
            company = str(item.get("company") or "").strip()
            recs.append(
                {
                    "kind": "text",
                    "id": sid,
                    "slug": "",
                    "title": q_title[:120],
                    "category": interview_type,
                    "difficulty": None,
                    "company": company,
                    "matched_concept": matched_c[:60],
                    "reason": f"对应薄弱点「{matched_c[:40]}」，来自真实题库（{sid[:24]}）" + (f" · {company}" if company else ""),
                    "entry_url": _build_practice_entry_url(
                        mode="specialized",
                        interview_type=interview_type,
                        focus=f"针对薄弱项「{matched_c[:40]}」复练：{q_title[:120]}",
                        from_label=f"推荐练习：{matched_c[:24]}",
                        question_id=sid,
                    ),
                    "has_reference_answer": bool(item.get("has_answer")),
                    "reference_excerpt": str(item.get("reference_excerpt") or "")[:240],
                }
            )
            if len(recs) >= lim:
                break

    return {
        "weak_concepts": concepts,
        "recommendations": recs[:lim],
    }


# =====================================================================
# 5. Report review tool: get_turn_detail(session_id, q_index)
# =====================================================================

GET_TURN_DETAIL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_turn_detail",
        "description": (
            "读取指定面试会话中某道主问的完整持久化问答详情（主问题干、候选人回答、追问与追问回答、"
            "评分理由与参考答案）。q_index 按报告页主问编号从 1 开始计数。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "integer",
                    "description": "面试会话 ID",
                },
                "q_index": {
                    "type": "integer",
                    "description": "主问编号（从 1 开始，对应报告中第 q_index 道主问）",
                },
            },
            "required": ["session_id", "q_index"],
        },
    },
}


def get_turn_detail(
    db_or_bind: Any,
    *,
    current_user_id: int,
    session_id: int,
    q_index: int,
    expected_session_id: int | None = None,
) -> dict[str, Any]:
    """Read persisted main-question turn details with strict ownership & 1-based q_index contract."""
    try:
        sid = int(session_id)
        q_idx = int(q_index)
    except (TypeError, ValueError):
        return {"error": "invalid_arguments"}

    if expected_session_id is not None and sid != int(expected_session_id):
        return {"error": "session_scope_mismatch"}

    close_after = False
    if isinstance(db_or_bind, Session):
        db = db_or_bind
    else:
        from sqlalchemy.orm import sessionmaker

        db = sessionmaker(bind=db_or_bind, autoflush=False, expire_on_commit=False)()
        close_after = True

    try:
        return _get_turn_detail_impl(db, current_user_id=current_user_id, sid=sid, q_idx=q_idx)
    finally:
        if close_after:
            db.close()


def _get_turn_detail_impl(
    db: Session,
    *,
    current_user_id: int,
    sid: int,
    q_idx: int,
) -> dict[str, Any]:
    session = db.get(InterviewSession, sid)
    if session is None or int(session.user_id) != int(current_user_id) or session.status == "deleting":
        return {"error": "not_found_or_forbidden"}

    if q_idx < 1:
        return {"error": "q_index_must_be_1_based"}

    state_data: dict[str, Any] = {}
    if session.state_json:
        try:
            parsed = json.loads(session.state_json)
            if isinstance(parsed, dict):
                state_data = parsed
        except json.JSONDecodeError:
            state_data = {}

    plan = state_data.get("plan") if isinstance(state_data.get("plan"), list) else []
    per_q_state = state_data.get("per_question") if isinstance(state_data.get("per_question"), dict) else {}

    report_row = db.scalars(select(ScoreReport).where(ScoreReport.session_id == sid)).first()
    report_data: dict[str, Any] = {}
    if report_row and report_row.report_json:
        try:
            parsed_rep = json.loads(report_row.report_json)
            if isinstance(parsed_rep, dict):
                report_data = parsed_rep
        except json.JSONDecodeError:
            report_data = {}

    q_row = db.scalars(
        select(Question).where(Question.session_id == sid, Question.q_index == q_idx - 1)
    ).first()
    db_answers: list[Answer] = []
    if q_row is not None:
        db_answers = list(
            db.scalars(
                select(Answer)
                .where(Answer.session_id == sid, Answer.question_id == q_row.id)
                .order_by(Answer.id.asc())
            ).all()
        )

    missing_fields: list[str] = []

    if q_idx <= len(plan):
        plan_q = plan[q_idx - 1]
        qid = str(plan_q.get("qid") or f"q{q_idx}")
        pq = per_q_state.get(qid) if isinstance(per_q_state.get(qid), dict) else {}
        turns = pq.get("turns") if isinstance(pq.get("turns"), list) else []

        main_turn = turns[0] if turns else {}
        main_question = (
            str(main_turn.get("question") or "").strip()
            or str(plan_q.get("text") or "").strip()
            or (str(q_row.text or "").strip() if q_row else "")
        )
        main_answer = str(main_turn.get("answer") or "").strip()
        if not main_answer and db_answers:
            main_answer = str(db_answers[0].content or "").strip()
        if not main_answer and pq.get("answers"):
            main_answer = str((pq.get("answers") or [""])[0] or "").strip()

        followups: list[dict[str, Any]] = []
        for f_idx, ft in enumerate(turns[1:], 1):
            if not isinstance(ft, dict):
                continue
            f_ref = str(ft.get("reference_answer") or "").strip()
            followups.append(
                {
                    "followup_index": f_idx,
                    "question": str(ft.get("question") or "").strip() or None,
                    "answer": str(ft.get("answer") or "").strip() or None,
                    "score": ft.get("score"),
                    "strengths": list(ft.get("strengths") or []),
                    "weaknesses": list(ft.get("weaknesses") or []),
                    "reference_answer": f_ref or None,
                }
            )

        # Match corresponding report per_question feedback & reference_answer
        rep_feedback = ""
        rep_ref = str(main_turn.get("reference_answer") or "").strip()
        rep_per_q = report_data.get("per_question") if isinstance(report_data.get("per_question"), list) else []
        main_rep_entries = [x for x in rep_per_q if isinstance(x, dict) and not x.get("is_followup")]
        if q_idx <= len(main_rep_entries):
            rep_item = main_rep_entries[q_idx - 1]
            rep_feedback = str(rep_item.get("feedback") or "").strip()
            if not rep_ref:
                rep_ref = str(rep_item.get("reference_answer") or "").strip()

        if not main_answer:
            missing_fields.append("main_answer")
        if not rep_ref:
            missing_fields.append("reference_answer")
        if not rep_feedback:
            missing_fields.append("feedback")
        if pq.get("score") is None and main_turn.get("score") is None:
            missing_fields.append("score")

        return {
            "session_id": sid,
            "q_index": q_idx,
            "q_index_convention": "1-based main question index matching report order",
            "qid": qid,
            "type": str(plan_q.get("type") or ""),
            "topic": str(plan_q.get("topic") or ""),
            "main_question": main_question or None,
            "main_answer": main_answer or None,
            "followups": followups,
            "score": pq.get("score") if pq.get("score") is not None else main_turn.get("score"),
            "strengths": list(pq.get("strengths") or main_turn.get("strengths") or []),
            "weaknesses": list(pq.get("weaknesses") or main_turn.get("weaknesses") or []),
            "feedback": rep_feedback or None,
            "reference_answer": rep_ref or None,
            "source_id": _question_source_id(plan_q) or None,
            "weakness_provenance": plan_q.get("weakness_provenance") or None,
            "adapted_from": plan_q.get("adapted_from") or None,
            "missing_fields": missing_fields,
        }

    # Fallback for legacy sessions without plan in state_json: index 1-based main items in report
    rep_per_q = report_data.get("per_question") if isinstance(report_data.get("per_question"), list) else []
    main_rep_entries = [x for x in rep_per_q if isinstance(x, dict) and not x.get("is_followup")]
    if q_idx <= len(main_rep_entries):
        rep_item = main_rep_entries[q_idx - 1]
        ans_list = [str(a).strip() for a in (rep_item.get("my_answers") or []) if str(a).strip()]
        ref_ans = str(rep_item.get("reference_answer") or "").strip()
        fb = str(rep_item.get("feedback") or "").strip()
        if not ans_list:
            missing_fields.append("main_answer")
        if not ref_ans:
            missing_fields.append("reference_answer")
        if not fb:
            missing_fields.append("feedback")
        return {
            "session_id": sid,
            "q_index": q_idx,
            "q_index_convention": "1-based main question index matching report order",
            "qid": f"q{q_idx}",
            "type": "unknown",
            "topic": str(rep_item.get("topic") or ""),
            "main_question": str(rep_item.get("question") or "").strip() or None,
            "main_answer": ans_list[0] if ans_list else None,
            "followups": [],
            "score": rep_item.get("score"),
            "strengths": list(rep_item.get("strengths") or []),
            "weaknesses": list(rep_item.get("weaknesses") or []),
            "feedback": fb or None,
            "reference_answer": ref_ans or None,
            "source_id": None,
            "weakness_provenance": None,
            "adapted_from": None,
            "missing_fields": missing_fields,
        }

    return {"error": f"q_index_out_of_range:total_main_questions={len(plan) or len(main_rep_entries)}"}
