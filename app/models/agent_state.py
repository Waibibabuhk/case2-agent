"""Agent 状态契约（说明书 §6.4）。

LangGraph 在图节点之间传递的就是这个状态字典；每次节点执行后由 runtime 写入
`agent_checkpoint` 表，审批恢复时按 trace_id 读取并加锁，保证只恢复一次。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, TypedDict

from app.models.domain import (
    Conflict,
    ConflictHypothesis,
    MaterialState,
    Recommendation,
    TaskSpec,
)


class AgentState(TypedDict, total=False):
    task_id: str
    trace_id: str
    material_id: str
    status: str
    trace: list[dict]
    states: dict[str, MaterialState]
    conflicts: list[Conflict]
    conflict_hypotheses: list[ConflictHypothesis]
    recommendations: list[Recommendation]
    auxiliary_recommendations: list[Recommendation]
    selected_rec: str | None
    approval_request_id: str | None
    approval_status: str | None
    final_action_result: dict | None
    verify_result: dict | None
    error: str | None
    last_updated_at: datetime
    task_spec: TaskSpec | None
    llm_mode: str
    llm_trace: list[dict]
    observation_plan: list[dict] | None
    case_memory_refs: list[str]
    llm_error: str | None
    manual_review: bool
    manual_review_reason: str | None
    route_kind: str | None
    escalation_reason: str | None
    summary: str | None


def empty_state(trace_id: str, task_id: str, material_id: str, task_spec: TaskSpec | None = None) -> AgentState:
    """新建一个 running 状态的初始 state。"""
    return AgentState(
        task_id=task_id,
        trace_id=trace_id,
        material_id=material_id,
        status="running",
        trace=[],
        states={},
        conflicts=[],
        conflict_hypotheses=[],
        recommendations=[],
        auxiliary_recommendations=[],
        selected_rec=None,
        approval_request_id=None,
        approval_status=None,
        final_action_result=None,
        verify_result=None,
        error=None,
        task_spec=task_spec,
        llm_mode="rule_fallback",
        llm_trace=[],
        observation_plan=None,
        case_memory_refs=[],
        llm_error=None,
        manual_review=False,
        manual_review_reason=None,
        route_kind=None,
        escalation_reason=None,
        summary=None,
    )


def public_state_view(state: AgentState) -> dict[str, Any]:
    """对外 API 视图（不直接暴露内部 trace 明细，evidence 转系统名 + detail）。"""
    return dict(state)
