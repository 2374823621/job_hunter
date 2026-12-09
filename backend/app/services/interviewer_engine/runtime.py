"""出题、参考答案整理与单轮记录辅助（由 InterviewTurnGraph 节点调用）。"""
from __future__ import annotations

import logging

from app.prompts.interview import (
    ASK_QUESTION_STREAM_SYSTEM,
    ASK_QUESTION_SYSTEM,
    INTERVIEWER_SYSTEM,
    REFERENCE_ANSWER_SYSTEM,
)
from app.schemas.interview import InterviewState

from .guards import (
    _conflicts_historical_question,
    _looks_like_vague_orchestration,
    looks_like_rubric,
)

logger = logging.getLogger(__name__)


class RuntimeMixin:
    def _close_turn(
        self,
        pq: dict,
        answer: str,
        score: float,
        strengths: list,
        weaknesses: list,
    ) -> None:
        """把当前 pending 问题与本轮作答落成独立 turn（报告拆条用）。"""
        turns = pq.setdefault("turns", [])
        asked = str(pq.get("pending_asked_text") or "").strip()
        ref = str(pq.get("pending_reference_answer") or "").strip()
        turns.append(
            {
                "question": asked,
                "answer": answer,
                "score": float(score),
                "strengths": list(strengths or []),
                "weaknesses": list(weaknesses or []),
                "reference_answer": ref,
                "is_followup": len(turns) > 0,
                "followup_feedback": dict(pq.get("pending_followup_feedback") or {}),
            }
        )
        pq["pending_asked_text"] = ""
        pq["pending_reference_answer"] = ""
        pq["pending_followup_feedback"] = {}

    def _stream_interviewer_message(self, text: str) -> None:
        if not text:
            return
        emit = getattr(self.llm, "emit_tokens", None)
        if callable(emit):
            emit(text)

    def _usable_reference(self, candidate: object, q: dict, asked: str) -> str:
        text = str(candidate or "").strip()
        if text and not looks_like_rubric(text) and len(text) >= 40:
            return text
        return self._compose_reference_answer(q, asked)

    def _compose_reference_answer(self, q: dict, asked: str) -> str:
        """生成候选人可见的完整口头参考答，绝不回落成 rubric 档位。"""
        bank = str(q.get("bank_answer") or "").strip()
        if bank and not looks_like_rubric(bank) and len(bank) >= 40:
            return bank
        asked = (asked or "").strip() or str(q.get("text") or q.get("topic") or "").strip()
        user = (
            f"面试官实际问出的问题：{asked}\n"
            f"主题：{q.get('topic') or ''}\n"
            f"关键问点：{q.get('text') or ''}\n"
            f"覆盖要点（只作提纲，禁止照抄档位原文）：{q.get('rubric') or '无'}\n"
        )
        try:
            raw = self.llm.chat_json(REFERENCE_ANSWER_SYSTEM, user)
            ans = str((raw or {}).get("reference_answer") or "").strip()
            if ans and not looks_like_rubric(ans) and len(ans) >= 80:
                return ans
        except Exception:
            logger.exception("compose reference_answer failed")
        return ""

    def _ask_question(self, state: InterviewState) -> str:
        q = state.plan[state.cursor]
        qid = q["qid"]
        pq = state.per_question[qid]
        if q["type"] == "coding":
            # 算法题：题面在编码界面展示，面试官只做简短引导，不重复题面
            message = (
                f"接下来是一道算法题：{q['topic']}。"
                "请在编辑器里完成实现，先点「运行」自测示例，确认无误后点「提交」。"
            )
            pq["pending_asked_text"] = message
            pq["pending_reference_answer"] = ""
            self._stream_interviewer_message(message)
            return message
        # 八股库真题：用规划阶段润色后的口头题面；参考答案优先题库要点
        bank_q = str(q.get("bank_question") or "").strip()
        if q.get("type") == "ba_gu" and bank_q:
            message = str(q.get("text") or bank_q).strip() or bank_q
            pq["pending_asked_text"] = message
            pq["pending_reference_answer"] = self._usable_reference(
                q.get("bank_answer"), q, message
            )
            self._stream_interviewer_message(message)
            return message
        past = self._past_summaries(state)
        chain_block = ""
        if q["type"] == "project" and state.project_chains:
            from app.services.project_cross import chain_block_for

            # 优先找 topic 里带项目名的拷打链，找不到则全量注入（提示只取相关）
            matched = None
            for pc in state.project_chains:
                if pc.get("project") and pc["project"] in q["topic"]:
                    matched = pc
                    break
            if matched is not None:
                chain_block = "\n\n【该项目拷打链——真实面试会怎么追问，可参考组织提问】\n" + chain_block_for(
                    [matched], matched["project"]
                )
            elif state.project_chains:
                chain_block = "\n\n【候选人的项目拷打链（仅当与本题相关时参考）】\n" + "\n".join(
                    chain_block_for([pc], pc["project"])
                    for pc in state.project_chains
                )
        if state.tg_material:
            chain_block += "\n\n【历史 TG 拷打网络节点（仅当回答自然触发时参考）】\n" + self._tg_material_block(state)
        user = (
            self._ctx_block(state)
            + "\n\n【候选人近期表现评估】\n"
            + self._performance_block(state)
            + "\n\n【前面已回答的问题与回答摘要】\n"
            + (past if past else "（无）")
            + "\n\n【已问过的主题，禁止重复提问】\n"
            + ("、".join(t["topic"] for t in state.plan[: state.cursor]) or "（无）")
            + chain_block
            + "\n\n【简历可引用白名单——仅这些才能说「简历中写到」】\n"
            + self._resume_cite_whitelist(state)
            + "\n\n【现在请向候选人提出下面这道题】\n"
            + f"主题：{q['topic']}\n关键问点（只选其中 1 个来问，禁止堆成清单）：{q['text']}"
            + (f"\n评分参考（rubric）：{q['rubric']}" if q.get("rubric") else "")
            + "\n要求：只围绕一个关键问点问出一道具体、自然的问题；结合简历与对话语境润色，可适当发挥衔接，严禁照搬素材/题库原句；"
            "严禁把多个问点串成一长串；"
            "若本题考点不在白名单内，禁止说简历提到过，直接按目标岗位提问即可"
        )
        streaming_ask = hasattr(self.llm, "emit_tokens") and hasattr(self.llm, "chat_stream")
        raw: dict = {}
        if streaming_ask:
            chunks: list[str] = []
            for delta in self.llm.chat_stream(ASK_QUESTION_STREAM_SYSTEM, user):
                if not delta:
                    continue
                chunks.append(delta)
                self._stream_interviewer_message(delta)
            question = "".join(chunks).strip()
            ref_answer = ""
        else:
            raw = self.llm.chat_json(ASK_QUESTION_SYSTEM, user)
            if not isinstance(raw, dict):
                raw = {}
            question = str(raw.get("question") or "").strip()
            ref_answer = str(raw.get("reference_answer") or "").strip()
            if not question:
                question = self.llm.chat_text(INTERVIEWER_SYSTEM, user)
        question = self._sanitize_resume_claim(question, state)
        # 出题硬去重：规划题签过了，口头现编仍可能撞历史换句题 / 空泛编排死循环
        asked_blobs = [
            str(t) for t in (state.avoid_topics or []) if str(t).strip()
        ] + [
            str(m.get("text") or "")
            for m in state.history
            if m.get("role") == "interviewer"
        ]
        need_retry = False
        if asked_blobs and _conflicts_historical_question(question, asked_blobs):
            need_retry = True
        if _looks_like_vague_orchestration(question):
            need_retry = True
        if need_retry:
            from app.services.session_guard_log import log_guard

            log_guard(
                state.session_id,
                "ask_question_retry",
                qid=qid,
                reason="vague_or_historical_dup",
                before=question[:80],
            )
            retry_user = (
                user
                + "\n\n【硬性重出】上一稿无效：与历史问法重复，或是空泛的「如何编排/设计多 Agent」。"
                "必须换成具体落地角度（失败重试、评测指标、权限、RAG 幻觉等），禁止再问编排空话。"
            )
            try:
                if streaming_ask:
                    q2 = self.llm.chat_text(ASK_QUESTION_STREAM_SYSTEM, retry_user).strip()
                    if (
                        q2
                        and not _looks_like_vague_orchestration(q2)
                        and not _conflicts_historical_question(q2, asked_blobs)
                    ):
                        question = q2
                else:
                    raw2 = self.llm.chat_json(ASK_QUESTION_SYSTEM, retry_user)
                    if isinstance(raw2, dict):
                        q2 = str(raw2.get("question") or "").strip()
                        if (
                            q2
                            and not _looks_like_vague_orchestration(q2)
                            and not _conflicts_historical_question(q2, asked_blobs)
                        ):
                            question = q2
                            raw = raw2
            except Exception:  # noqa: BLE001
                pass
        pq["pending_asked_text"] = question
        pq["pending_reference_answer"] = self._usable_reference(ref_answer, q, question)
        if not streaming_ask:
            self._stream_interviewer_message(question)
        return question
