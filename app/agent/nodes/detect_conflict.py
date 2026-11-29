"""冲突检测节点（事实层规则唯一来源，说明书 §9.2 detect_conflict）。

- 主冲突只能由这里的规则生成；LLM 只输出根因假设（ConflictHypothesis），
  不得新增 conflict_type、不得改变 severity。
- `detect_conflicts()` 是纯函数，dashboard 也复用它。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Deterministic conflict detection; rules are the only
# - source of conflict facts and default severity.
# --------------------------------------------------------------------------- #

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.agent.context import AgentContext
from app.agent.llm_client import call_llm_checked
from app.agent.serialization import compact_states
from app.agent.validators import HypothesisList, validate_hypotheses
from app.models.agent_state import AgentState
from app.models.domain import (
    Conflict,
    ConflictHypothesis,
    MaterialState,
    Severity,
)
from app.utils.timeutils import now_utc

_DEFAULT_SEVERITY: dict[str, Severity] = {
    "planned_vs_physical": Severity.HIGH,
    "wip_not_ready": Severity.MEDIUM,
    "supplier_delay_unreflected": Severity.MEDIUM,
    "sync_lag": Severity.LOW,
    "reservation_mismatch": Severity.MEDIUM,
    "quality_or_batch_blocked": Severity.HIGH,
}


def _payload(states: dict[str, MaterialState], system: str) -> dict[str, Any]:
    state = states.get(system)
    return state.payload if state is not None else {}


def _present(states: dict[str, MaterialState], *systems: str) -> bool:
    return all(system in states and states[system].payload for system in systems)


def _num(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _conflict(
    material_id: str,
    conflict_type: str,
    description: str,
    evidence: list[MaterialState],
) -> Conflict:
    return Conflict(
        conflict_id=f"C-{conflict_type}-{material_id}",
        material_id=material_id,
        conflict_type=conflict_type,
        severity=_DEFAULT_SEVERITY[conflict_type],
        description=description,
        evidence=evidence,
    )


def detect_conflicts(
    states: dict[str, MaterialState],
    *,
    material_id: str,
    data_ttl_sec: int,
    now: datetime | None = None,
) -> list[Conflict]:
    """按说明书 §9.2 的 6 条规则生成主冲突（纯函数，无 LLM）。"""
    conflicts: list[Conflict] = []
    erp = _payload(states, "ERP")
    wms = _payload(states, "WMS")
    mes = _payload(states, "MES")
    srm = _payload(states, "SRM")

    # 1) planned_vs_physical：ERP 判齐套，WMS 实物不可拣
    if _present(states, "ERP", "WMS") and erp.get("kit_ready") is True and _num(wms.get("physical_available")) <= 0:
        conflicts.append(
            _conflict(
                material_id,
                "planned_vs_physical",
                f"ERP 判齐套（available_qty={_num(erp.get('available_qty')):.0f}），"
                f"WMS 实物可拣量为 {_num(wms.get('physical_available')):.0f}",
                [states["ERP"], states["WMS"]],
            )
        )

    # 2) wip_not_ready：MES 在制未完成，但 ERP 已计入
    if _present(states, "ERP", "MES") and mes.get("wip_status") != "completed" and _num(erp.get("in_production")) > 0:
        conflicts.append(
            _conflict(
                material_id,
                "wip_not_ready",
                f"MES 在制状态 {mes.get('wip_status')}（{_num(mes.get('wip_qty')):.0f} 件未完工），"
                f"ERP 已计入在制 {_num(erp.get('in_production')):.0f}",
                [states["ERP"], states["MES"]],
            )
        )

    # 3) supplier_delay_unreflected：SRM 交期延迟，ERP 未同步
    if _present(states, "ERP", "SRM") and srm.get("lead_time_delayed") is True and _num(erp.get("in_transit")) > 0:
        conflicts.append(
            _conflict(
                material_id,
                "supplier_delay_unreflected",
                f"SRM 交期延迟（承诺交期 {srm.get('promised_date')}），ERP 仍有在途 {_num(erp.get('in_transit')):.0f}",
                [states["ERP"], states["SRM"]],
            )
        )

    # 4) sync_lag：ERP 与 WMS 数据时间差超过 TTL
    if "ERP" in states and "WMS" in states and _present(states, "ERP", "WMS"):
        anchor = now or now_utc()
        lag = abs((states["ERP"].as_of - states["WMS"].as_of).total_seconds())
        if lag > float(data_ttl_sec):
            conflicts.append(
                _conflict(
                    material_id,
                    "sync_lag",
                    f"ERP 与 WMS 数据时间差 {lag:.0f} 秒，超过 TTL {data_ttl_sec} 秒",
                    [states["ERP"], states["WMS"]],
                )
            )

    # 5) reservation_mismatch：预留/锁定口径不一致
    if _present(states, "ERP", "WMS"):
        erp_reserved = _num(erp.get("reserved"))
        wms_reserved = _num(wms.get("reserved"))
        if (erp_reserved > 0 and wms_reserved == 0) or (wms_reserved > 0 and erp_reserved == 0):
            conflicts.append(
                _conflict(
                    material_id,
                    "reservation_mismatch",
                    f"ERP 预留 {erp_reserved:.0f}，WMS 锁定 {wms_reserved:.0f}，预留口径不一致",
                    [states["ERP"], states["WMS"]],
                )
            )

    # 6) quality_or_batch_blocked：质检冻结/过期，但 ERP 仍计可用
    if _present(states, "ERP", "WMS"):
        blocked = _num(wms.get("quality_frozen")) + _num(wms.get("expired_qty"))
        if blocked > 0 and _num(erp.get("available_qty")) > 0:
            conflicts.append(
                _conflict(
                    material_id,
                    "quality_or_batch_blocked",
                    f"WMS 质检冻结/过期 {blocked:.0f}，ERP 仍计可用 {_num(erp.get('available_qty')):.0f}",
                    [states["ERP"], states["WMS"]],
                )
            )

    return conflicts


def _rule_hypotheses(conflicts: list[Conflict], states: dict[str, MaterialState]) -> list[ConflictHypothesis]:
    """LLM 不可用时的规则归因（仅展示用）。"""
    templates: dict[str, tuple[str, list[str]]] = {
        "planned_vs_physical": (
            "ERP 按账面/在途/在制计入计划可用，WMS 实物尚未上架，导致计划口径与实物口径不一致",
            ["planned_available", "receiving_pending", "planned_vs_physical"],
        ),
        "wip_not_ready": (
            "MES 在制尚未完工，ERP 已把在制量计入计划可用",
            ["in_production", "wip_in_progress", "wip_not_ready"],
        ),
        "supplier_delay_unreflected": (
            "SRM 供应商交期已延迟，ERP 在途量尚未同步更新",
            ["lead_time_delayed", "in_transit", "supplier_delay_unreflected"],
        ),
        "sync_lag": (
            "ERP 与 WMS 的 as_of 时间差超过 TTL，状态可能不是同一时刻的快照",
            ["as_of", "data_ttl", "sync_lag"],
        ),
        "reservation_mismatch": (
            "ERP 的预留逻辑与 WMS 的锁定逻辑口径不同",
            ["reserved", "reservation_mismatch"],
        ),
        "quality_or_batch_blocked": (
            "WMS 批次被质检冻结或已过期，ERP 可用量未扣减这部分",
            ["quality_frozen", "expired_qty", "quality_or_batch_blocked"],
        ),
    }
    hypotheses: list[ConflictHypothesis] = []
    for index, conflict in enumerate(conflicts, start=1):
        root_cause, chain = templates.get(
            conflict.conflict_type,
            ("规则归因：冲突由多系统口径差异导致", [conflict.conflict_type]),
        )
        hypotheses.append(
            ConflictHypothesis(
                hypothesis_id=f"H-{index:03d}",
                conflict_id=conflict.conflict_id,
                root_cause=root_cause,
                causal_chain=list(chain),
                missing_evidence=[],
                suggested_queries=[],
                confidence=0.6,
                source="rule",
            )
        )
    return hypotheses


async def detect_conflict(state: AgentState, ctx: AgentContext) -> dict[str, Any]:
    """LangGraph 节点：规则检测 + LLM 归因（归因不改主冲突）。"""
    material_id = state["material_id"]
    states = state.get("states") or {}
    conflicts = detect_conflicts(
        states,
        material_id=material_id,
        data_ttl_sec=int(ctx.config["data_ttl_sec"]),
    )

    llm_mode = state.get("llm_mode", "rule_fallback")
    llm_trace: list[dict] = list(state.get("llm_trace") or [])
    hypotheses: list[ConflictHypothesis] = []
    llm_error = state.get("llm_error")

    if ctx.llm_enabled and conflicts:
        payload = {
            "material_id": material_id,
            "trace_id": ctx.trace_id,
            "conflicts": [conflict.model_dump(mode="json") for conflict in conflicts],
            "states": compact_states(states),
        }
        result, mode = await call_llm_checked(ctx.llm, "hypothesize_conflicts", payload, HypothesisList, ctx.trace_id)
        if result is not None:
            hypotheses = validate_hypotheses(result.hypotheses, conflicts)
        llm_trace.append({"node": "hypothesize_conflicts", "mode": mode, "accepted": len(hypotheses)})
        if hypotheses:
            llm_mode = "llm"
        elif mode == "rule_fallback":
            llm_error = "LLM 归因失败，使用规则归因"
    if not hypotheses:
        hypotheses = _rule_hypotheses(conflicts, states)

    step = {
        "node": "detect_conflict",
        "output": {
            "conflicts": [conflict.model_dump(mode="json") for conflict in conflicts],
            "conflict_hypotheses": [hypothesis.model_dump(mode="json") for hypothesis in hypotheses],
        },
    }
    return {
        "conflicts": conflicts,
        "conflict_hypotheses": hypotheses,
        "llm_mode": llm_mode,
        "llm_trace": llm_trace,
        "llm_error": llm_error,
        "trace": list(state.get("trace") or []) + [step],
        "last_updated_at": now_utc(),
    }
