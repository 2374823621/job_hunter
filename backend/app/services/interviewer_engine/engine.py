"""面试业务原子能力聚合器（供 LangGraph 节点复用）。

所有流程编排（建场、自我介绍、作答、并行评分/追问、算法题提交、终评与崩溃恢复）
已全量迁移至 app.services.interview_graph（CreateInterviewGraph / InterviewTurnGraph /
FinalizeReportSubgraph）；本类仅保留各图节点调用的领域上下文、检索辅助、题单构建、
出题与报告消毒等纯业务能力。
"""
from __future__ import annotations

from app.services.llm.client import LlmPort

from .bagu import BaguMixin
from .context import ContextMixin
from .planning import PlanningMixin
from .report import ReportMixin
from .retrieval import RetrievalMixin
from .runtime import RuntimeMixin


class InterviewEngine(
    RetrievalMixin,
    PlanningMixin,
    BaguMixin,
    RuntimeMixin,
    ContextMixin,
    ReportMixin,
):
    def __init__(self, llm: LlmPort) -> None:
        self.llm = llm
        self._enterprise_hits: list[dict] = []
        self._company_display: str = ""
        self._asked_norms: set[str] = set()
        self._plan_roles: list[str] = []
        self._plan_skills: list[str] = []
        self._plan_company_id: str | None = None
        self._plan_project_n = 0
        self._plan_ba_gu_n = 0
        self._plan_hr_n = 0
        self._plan_role_explicit = False
        self._proj_q_role_cache: dict[str, bool] = {}
        self._askable_capacity: dict = {}
        self._graph_retrieval_meta: dict = {}
        self._graph_runtime = None
        self._graph_domain_concept_ids: list[str] = []
        self._graph_project_question_ids: set[str] = set()
        self._tg_project_anchors: dict[str, dict[str, list[str]]] = {}
