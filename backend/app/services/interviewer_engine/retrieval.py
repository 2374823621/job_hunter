"""检索辅助：召回结构压缩、B 路候选勾选、LLM 滤岗与可问容量诊断（由 CreateInterviewGraph 调用）。"""
from __future__ import annotations

import json
import time

from app.schemas.interview import InterviewState

from .guards import _is_suspect_pure_backend_project_blob


class EmptyGraphResult(ValueError):
    """No eligible graph material; the original retrieval route must run."""


class RetrievalMixin:
    @staticmethod
    def _compact_retrieved_questions(
        role_hits: list[dict], scene_hits: list[dict]
    ) -> list[dict]:
        """保留原始召回题的可审计结构，供执行阶段追问官参考。

        ``retrieved_material`` 是给规划官看的文本；执行阶段还需要知道题目
        来自哪一路、题目 ID 和原始答案要点，否则无法区分“直接用了召回题”
        和“沿拷打链追问”。这里按 canonical/question_id 去重，但合并来源路。
        """
        out: list[dict] = []
        by_key: dict[str, dict] = {}
        for lane, hits in (("role", role_hits), ("scene", scene_hits)):
            for hit in hits:
                question = str(hit.get("question") or "").strip()
                if not question:
                    continue
                key = str(
                    hit.get("canonical_question_id")
                    or hit.get("question_id")
                    or hit.get("normalized_question")
                    or question
                )
                item = by_key.get(key)
                if item is None:
                    item = {
                        "question_id": hit.get("question_id") or key,
                        "canonical_question_id": hit.get("canonical_question_id") or key,
                        "question": question,
                        "answer": str(hit.get("answer") or "")[:500],
                        "company": hit.get("company"),
                        "roles": list(hit.get("roles") or [])[:5],
                        "business_scene": list(hit.get("business_scene") or [])[:5],
                        "tech_scene": list(hit.get("tech_scene") or [])[:5],
                        "source_file": hit.get("source_file"),
                        "graph_project_id": hit.get("graph_project_id"),
                        "graph_project_name": hit.get("graph_project_name"),
                        "graph_direct_scene": bool(hit.get("graph_direct_scene")),
                        "source_lanes": [],
                    }
                    by_key[key] = item
                    out.append(item)
                if lane not in item["source_lanes"]:
                    item["source_lanes"].append(lane)
        return out

    def _select_b_lane_query(
        self,
        state: InterviewState,
        roles: list[str],
        timings: dict[str, float] | None = None,
    ) -> tuple[list[str], list[str]]:
        """本场 B 路 scenes/skills：LLM 从简历闭集勾选，失败则规则兜底。"""
        from app.services.b_lane_query import (
            B_LANE_QUERY_SYSTEM,
            build_b_lane_user,
            clip_b_lane_query,
            collect_resume_scenes,
            collect_resume_skills,
            fallback_b_lane_query,
        )
        from app.services.session_guard_log import log_guard

        profile = state.profile or {}
        if not collect_resume_scenes(profile) and not collect_resume_skills(profile):
            return [], []

        t0 = time.perf_counter()
        source = "fallback"
        try:
            raw = self.llm.chat_json(
                B_LANE_QUERY_SYSTEM,
                build_b_lane_user(profile, state.target_role, roles),
                max_retries=1,
            )
            scenes, skills = clip_b_lane_query(raw, profile=profile)
            if scenes or skills:
                source = "llm"
            else:
                scenes, skills = fallback_b_lane_query(profile)
                log_guard(
                    state.session_id,
                    "b_lane_query_empty_fallback",
                    role_n=len(roles),
                )
        except Exception as exc:  # noqa: BLE001
            scenes, skills = fallback_b_lane_query(profile)
            log_guard(
                state.session_id,
                "b_lane_query_failed",
                reason=type(exc).__name__,
            )
        if timings is not None:
            timings["b_lane_query_s"] = time.perf_counter() - t0
            timings["b_lane_query_source"] = 1.0 if source == "llm" else 0.0
        from app.services.create_timing_log import step as trace_step

        trace_step(
            state.session_id,
            "b_lane_query",
            duration_s=round(time.perf_counter() - t0, 2),
            source=source,
            scenes=len(scenes),
            skills=len(skills),
        )
        return scenes, skills

    def _filter_hits_by_llm(
        self,
        roles: list[str],
        hits: list[dict],
        session_id: int | None = None,
        *,
        lane: str = "role_filter",
    ) -> list[dict]:
        """LLM 语义校验：按题目内容剔除与目标岗位无关的题（防规则标签误标）。

        被剔除的题写入 tag_mismatch 审核队列，供运维定期处理。
        失败降级：返回原 hits（不阻塞面试）。
        """
        from app.services.session_guard_log import log_guard

        if not hits:
            return hits
        from app.services.job_roles import role_name

        role_label = "、".join(role_name(r) for r in roles[:2])
        lines = [f"{i + 1}. {h.get('question','')}" for i, h in enumerate(hits)]
        agent_extra = ""
        if roles and roles[0] in {"agent_dev", "llm"}:
            agent_extra = (
                "\n特别规则：目标岗位是 AI Agent / 大模型应用时，"
                "必须剔除纯 Java 后端、纯 Redis 缓存、MQ、JVM、分布式锁、秒杀等串岗题；"
                "只保留 Agent/RAG/工具调用/记忆/编排/评测/多智能体相关，"
                "或能把业务项目改写成 Agent 视角的题。"
            )
        user = (
            f"目标岗位：{role_label}\n"
            "以下是检索出的候选面试题（编号+题目），剔除与目标岗位无关的题：\n"
            "必须剔除：目录/合集标题、求职攻略、错题乱题、明显文不对题、"
            "与目标岗位无关的串岗题、纯复制粘贴无技术含量的碎片。\n"
            "如目标岗位是 Java 后端，C/C++ 题、前端题、算法岗题、运维题等都要剔除；"
            "与岗位相关但更偏其他细分方向的题（如 Java 岗中的前端题）也要剔除。"
            + agent_extra
            + "\n\n"
            + "\n".join(lines)
            + "\n\n只输出保留的题号数组，如 {\"keep\": [1, 3, 5]}，不要任何其他文字。"
        )
        try:
            result = self.llm.chat_json(
                "你是岗位匹配专家，严格按目标岗位筛选面试题。输出 JSON，不要任何其他文字。",
                user,
                max_retries=1,
            )
            keep = [int(x) for x in (result.get("keep") or [])]
            keep_set = {i for i in keep if 1 <= i <= len(hits)}
            kept = [hits[i - 1] for i in sorted(keep_set)]
            removed = [h for i, h in enumerate(hits, start=1) if i not in keep_set]
            if removed:
                from app.services.tag_mismatch_queue import enqueue_llm_filtered_hits

                enqueue_llm_filtered_hits(
                    removed,
                    roles=roles,
                    lane=lane,
                    session_id=session_id,
                )
            # 过滤后若为空（LLM 判断全无关），保留原样由规划官兜底
            if not kept:
                log_guard(
                    session_id,
                    "llm_filter_empty_kept_original",
                    lane=lane,
                    before_n=len(hits),
                )
            return kept if kept else hits
        except Exception as exc:  # noqa: BLE001
            log_guard(
                session_id,
                "llm_filter_degraded",
                lane=lane,
                before_n=len(hits),
                reason=type(exc).__name__,
            )
            return hits

    def _project_question_role_ok(self, blob: str, target_role: str) -> bool:
        """项目题签岗位适配：规则只标疑似，歧义题交 LLM 诊断（避免误杀 Redis-in-Agent 等）。"""
        if not target_role or not (blob or "").strip():
            return True
        cache_key = f"{target_role}::{blob[:240]}"
        if cache_key in self._proj_q_role_cache:
            return self._proj_q_role_cache[cache_key]
        if not _is_suspect_pure_backend_project_blob(blob, target_role):
            self._proj_q_role_cache[cache_key] = True
            return True
        if self.llm is None:
            self._proj_q_role_cache[cache_key] = False
            return False
        user = (
            f"目标岗位：{target_role}\n"
            f"项目题签：{blob[:500]}\n\n"
            "该题签是否适合目标岗位面试？\n"
            "- 保留：能从岗位视角深挖（例 Redis 用于 Agent 会话记忆/工具结果缓存/RAG 热数据）\n"
            "- 剔除：纯 Java 后端考点（缓存击穿、分布式锁、JVM）且无法合理改写成岗位题\n"
            '只输出 JSON：{"keep": true/false, "reason": "一句话"}'
        )
        try:
            result = self.llm.chat_json(
                "你是岗位匹配专家，判断项目面试题签是否适合目标岗位。",
                user,
                max_retries=1,
            )
            ok = bool(result.get("keep"))
        except Exception:  # noqa: BLE001
            ok = False
        self._proj_q_role_cache[cache_key] = ok
        return ok

    def _llm_diagnose_project_askable(
        self,
        project_name: str,
        project: dict,
        target_role: str,
        resume_raw: str,
    ) -> dict:
        """LLM 诊断：混合栈/边界项目是否值得从岗位视角深挖。"""
        user = (
            f"目标岗位：{target_role}\n"
            f"项目名：{project_name}\n"
            f"项目画像：{json.dumps(project, ensure_ascii=False)[:1200]}\n"
            f"简历摘录：{(resume_raw or '')[:800]}\n\n"
            "即使主技术栈是 Java/Redis，只要简历里写过 Agent/RAG/智能体相关工作，"
            "或可以用目标岗位视角合理深挖，就应判为可问。"
            'JSON: {"askable": true/false, "slots": 1-2, "angle": "建议问法方向"}'
        )
        try:
            return self.llm.chat_json(
                "你是岗位匹配专家，判断简历项目是否适合目标岗位面试深挖。",
                user,
                max_retries=1,
            )
        except Exception:  # noqa: BLE001
            return {"askable": False}

    def _refine_askable_capacity(self, state: InterviewState, capacity: dict) -> dict:
        """对规则未覆盖的边界项目做 LLM 诊断（如点评项目里含 Agent 段落）。"""
        from app.services.job_roles import (
            agent_signal_count,
            project_role_score,
            rank_resume_projects,
            resolve_target_roles,
        )

        if not state.target_role:
            return capacity
        profile = state.profile or {}
        role_ids = resolve_target_roles(state.target_role)
        askable = list(capacity.get("askable") or [])
        names = {str(x.get("name") or "") for x in askable}
        for p in rank_resume_projects(profile, state.target_role)[:3]:
            name = str(p.get("name") or "").strip()
            if not name or name in names:
                continue
            text = json.dumps(p, ensure_ascii=False)
            score = project_role_score(p, role_ids, profile)
            if score >= 0.5 or agent_signal_count(text) >= 1:
                continue
            if score < -0.5:
                continue
            diag = self._llm_diagnose_project_askable(
                name, p, state.target_role, state.resume_raw
            )
            if not diag.get("askable"):
                continue
            chain_n = 0
            for pc in state.project_chains or []:
                if str(pc.get("project") or "").strip() == name:
                    chain_n = len(pc.get("chains") or [])
                    break
            askable.append(
                {
                    "kind": "project",
                    "name": name,
                    "slots": min(2, max(1, int(diag.get("slots") or 1))),
                    "role_score": score,
                    "chain_count": chain_n,
                    "mixed_stack": True,
                    "llm_diagnosed": True,
                    "angle": str(diag.get("angle") or ""),
                }
            )
            names.add(name)
        capacity["askable"] = askable
        capacity["max_project_questions"] = sum(int(x.get("slots") or 0) for x in askable)
        capacity["has_askable"] = capacity["max_project_questions"] > 0
        capacity["role_relevant_items"] = len(askable)
        return capacity
