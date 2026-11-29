"""交叉验证节点（severity 唯一提升点，说明书 §9.2 cross_validate）。

- 任一 evidence STALE/MISSING → data_quality_warning=True；
- earliest_available_time = max(MES.expected_completion, SRM.promised_date)（按 conflict 引用系统取）；
- severity 仅提升一次：仅当引用 SRM 且 supplier_confirm_status=="unreachable"，
  或自身 data_quality_warning==True；high 封顶。
- 关键系统 MISSING 且无法判定时置 manual_review，交给 route_approval 直接 escalated。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.agent.context import AgentContext
from app.models.agent_state import AgentState
from app.models.domain import SEVERITY_ORDER, Conflict, MaterialState, Severity, SourceStatus
from app.utils.timeutils import max_datetime, now_utc, parse_time_value

_CRITICAL_SYSTEMS = ("ERP", "WMS", "MES", "SRM")

_ELEVATION: dict[Severity, Severity] = {
    Severity.LOW: Severity.MEDIUM,
    Severity.MEDIUM: Severity.HIGH,
    Severity.HIGH: Severity.HIGH,
}


def _time_from_payload(payload: dict[str, Any], key: str) -> datetime | None:
    value = payload.get(key)
    if value in (None, ""):
        return None
    try:
        return parse_time_value(value)
    except Exception:
        return None


def _evidence_dq(evidence: list[MaterialState]) -> bool:
    return any(state.source_status in (SourceStatus.STALE, SourceStatus.MISSING) for state in evidence)


def _earliest_available(evidence: list[MaterialState]) -> datetime | None:
    candidates: list[datetime | None] = []
    for state in evidence:
        if state.system == "MES":
            candidates.append(_time_from_payload(state.payload, "expected_completion"))
        if state.system == "SRM":
            candidates.append(_time_from_payload(state.payload, "promised_date"))
    return max_datetime(*candidates) if candidates else None


def _references_srm(conflict: Conflict) -> bool:
    return any(state.system == "SRM" for state in conflict.evidence)


def _srm_unreachable(states: dict[str, MaterialState]) -> bool:
    srm = states.get("SRM")
    if srm is None:
        return False
    return srm.payload.get("supplier_confirm_status") == "unreachable"


def cross_validate_conflicts(
    conflicts: list[Conflict],
    states: dict[str, MaterialState],
) -> list[Conflict]:
    """对每个 conflict 计算 data_quality_warning / earliest_available_time，并唯一一次提升 severity。"""
    validated: list[Conflict] = []
    unreachable = _srm_unreachable(states)
    for conflict in conflicts:
        data_quality_warning = _evidence_dq(conflict.evidence)
        earliest = _earliest_available(conflict.evidence)
        severity = conflict.severity
        should_elevate = data_quality_warning or (_references_srm(conflict) and unreachable)
        if should_elevate and SEVERITY_ORDER[severity.value] < SEVERITY_ORDER[Severity.HIGH.value]:
            severity = _ELEVATION[severity]
        validated.append(
            conflict.model_copy(
                update={
                    "data_quality_warning": data_quality_warning,
                    "earliest_available_time": earliest,
                    "severity": severity,
                }
            )
        )
    return validated


def needs_manual_review(states: dict[str, MaterialState], conflicts: list[Conflict]) -> tuple[bool, str | None]:
    """关键系统 MISSING/STALE 且无法判定时 → manual_review（不得静默结束）。"""
    if conflicts:
        return False, None
    missing = [system for system in _CRITICAL_SYSTEMS if system not in states or states[system].source_status is SourceStatus.MISSING]
    if missing:
        return True, f"关键系统数据缺失且无法判定：{','.join(missing)}"
    stale = [system for system in _CRITICAL_SYSTEMS if system in states and states[system].source_status is SourceStatus.STALE]
    if len(stale) == len(_CRITICAL_SYSTEMS):
        return True, "四系统数据全部过期，无法判定"
    return False, None


async def cross_validate(state: AgentState, ctx: AgentContext) -> dict[str, Any]:
    """LangGraph 节点：交叉验证 + manual_review 闸门判断。"""
    states = state.get("states") or {}
    conflicts = list(state.get("conflicts") or [])
    validated = cross_validate_conflicts(conflicts, states)
    manual_review, reason = needs_manual_review(states, validated)

    step = {
        "node": "cross_validate",
        "output": {
            "conflicts": [conflict.model_dump(mode="json") for conflict in validated],
            "manual_review": manual_review,
            "manual_review_reason": reason,
        },
    }
    return {
        "conflicts": validated,
        "manual_review": manual_review,
        "manual_review_reason": reason,
        "trace": list(state.get("trace") or []) + [step],
        "last_updated_at": now_utc(),
    }
