"""API 层序列化辅助：把内部 AgentState 转成前端/验收契约要求的 JSON。

Evidence 处理（DECISIONS D1）：`conflicts[].evidence` 输出系统名列表，
完整证据放 `evidence_detail`，同时满足说明书 §13 示例与 §6.1 领域模型。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.models.agent_state import AgentState
from app.models.domain import ApprovalRequest, Conflict, MaterialState, Recommendation, TaskSpec
from app.utils.timeutils import iso, now_utc


def _dt(value: datetime | None) -> str | None:
    return iso(value) if value is not None else None


def material_state_view(state: MaterialState) -> dict[str, Any]:
    age = max(0, int((now_utc() - state.as_of).total_seconds()))
    return {
        "material_id": state.material_id,
        "system": state.system,
        "as_of": iso(state.as_of),
        "age_sec": age,
        "source_status": state.source_status.value,
        "payload": state.payload,
    }


def conflict_view(conflict: Conflict) -> dict[str, Any]:
    return {
        "conflict_id": conflict.conflict_id,
        "material_id": conflict.material_id,
        "conflict_type": conflict.conflict_type,
        "severity": conflict.severity.value,
        "description": conflict.description,
        "data_quality_warning": conflict.data_quality_warning,
        "earliest_available_time": _dt(conflict.earliest_available_time),
        "evidence": sorted({state.system for state in conflict.evidence}),
        "evidence_detail": [material_state_view(state) for state in conflict.evidence],
    }


def recommendation_view(rec: Recommendation) -> dict[str, Any]:
    return rec.model_dump(mode="json")


def hypothesis_view(hypothesis) -> dict[str, Any]:
    return hypothesis.model_dump(mode="json")


def task_spec_view(task_spec: TaskSpec | None) -> dict[str, Any] | None:
    if task_spec is None:
        return None
    return task_spec.model_dump(mode="json")


def approval_view(request: ApprovalRequest) -> dict[str, Any]:
    return request.model_dump(mode="json")


def state_view(state: AgentState) -> dict[str, Any]:
    """GET /agent/{trace_id} 响应体（说明书 §12.5）。"""
    return {
        "trace_id": state.get("trace_id"),
        "task_id": state.get("task_id"),
        "material_id": state.get("material_id"),
        "status": state.get("status"),
        "llm_mode": state.get("llm_mode"),
        "llm_error": state.get("llm_error"),
        "task_spec": task_spec_view(state.get("task_spec")),
        "conflicts": [conflict_view(conflict) for conflict in state.get("conflicts") or []],
        "conflict_hypotheses": [hypothesis_view(item) for item in state.get("conflict_hypotheses") or []],
        "recommendations": [recommendation_view(rec) for rec in state.get("recommendations") or []],
        "auxiliary_recommendations": [
            recommendation_view(rec) for rec in state.get("auxiliary_recommendations") or []
        ],
        "selected_rec": state.get("selected_rec"),
        "approval_request_id": state.get("approval_request_id"),
        "approval_status": state.get("approval_status"),
        "final_action_result": state.get("final_action_result"),
        "verify_result": state.get("verify_result"),
        "case_memory_refs": state.get("case_memory_refs") or [],
        "observation_plan": state.get("observation_plan"),
        "manual_review": state.get("manual_review"),
        "manual_review_reason": state.get("manual_review_reason"),
        "escalation_reason": state.get("escalation_reason"),
        "error": state.get("error"),
        "summary": state.get("summary"),
        "last_updated_at": _dt(state.get("last_updated_at")),
    }


def audit_step_view(step: dict[str, Any]) -> dict[str, Any]:
    return step
