"""执行后对账节点（说明书 §9.2 verify）。

输出 `verify_result`：各系统执行前值、预期变化、Mock 执行后的值，以及是否回写。
明确标注：Mock 写操作只做 UI 乐观更新，不修改 ERP/MES/SRM/WMS 的 JSON 真实状态。
"""

from __future__ import annotations

from typing import Any

from app.agent.context import AgentContext
from app.agent.nodes.route_approval import find_recommendation
from app.models.agent_state import AgentState
from app.models.domain import MaterialState
from app.utils.timeutils import now_utc

_KEY_METRIC: dict[str, str] = {
    "ERP": "available_qty",
    "WMS": "physical_available",
    "MES": "wip_qty",
    "SRM": "in_transit",
}

_MOCK_NOTE = "演示环境只做模拟更新，未回写真实系统；点侧边栏「重置演示数据」或重启服务可恢复初始值"


def _before_value(states: dict[str, MaterialState], system: str) -> float | str:
    state = states.get(system)
    if state is None:
        return 0.0
    if system == "SRM":
        # SRM 本身不携带数量，用 ERP 在途量代表“SRM 影响的数量”口径（与 §13 示例一致）
        erp = states.get("ERP")
        transit = erp.payload.get("in_transit", 0.0) if erp is not None else 0.0
        try:
            return float(transit)
        except (TypeError, ValueError):
            return 0.0
    value = state.payload.get(_KEY_METRIC[system], 0.0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def _entry(before: float | str, expected: float | str, after: float | str, *, written_back: bool = False) -> dict[str, Any]:
    return {"before": before, "expected": expected, "after_mock": after, "written_back": written_back}


def build_verify_result(
    rec,
    states: dict[str, MaterialState],
    final_action_result: dict[str, Any] | None,
) -> dict[str, Any]:
    """构造各系统对账摘要（形状与说明书 §13 示例一致）。"""
    systems: dict[str, Any] = {
        system: _entry(_before_value(states, system), _before_value(states, system), _before_value(states, system))
        for system in ("WMS", "ERP", "MES", "SRM")
    }

    if rec is None or final_action_result is None:
        return {"WMS": systems["WMS"], "ERP": systems["ERP"], "MES": systems["MES"], "SRM": systems["SRM"], "note": "未执行动作"}

    action_type = rec.action_type
    result = final_action_result
    written_back = False

    if action_type == "cross_warehouse_transfer":
        before = _before_value(states, "WMS")
        after = result.get("new_physical_available", before)
        systems["WMS"] = _entry(before, after, after, written_back=written_back)
        note = f"WMS 实物可拣量 {before} → {after}（模拟）；其他仓调拨后 {result.get('new_other_warehouse_qty')}"
    elif action_type == "expedite_wip":
        mes = states.get("MES")
        before = mes.payload.get("expected_completion") if mes else None
        after = result.get("new_expected_completion", before)
        systems["MES"] = _entry(before or "-", after or "-", after or "-", written_back=written_back)
        note = f"MES 预计完工 {before} → {after}（模拟）；真实 MES 未回写"
    elif action_type == "escalate_supplier":
        srm = states.get("SRM")
        before = srm.payload.get("promised_date") if srm else None
        after = result.get("new_promised_date", before)
        systems["SRM"] = _entry(before or "-", after or "-", after or "-", written_back=written_back)
        note = f"SRM 承诺交期 {before} → {after}（模拟催办结果）；真实 SRM 未回写"
    elif action_type == "delay_schedule":
        erp = states.get("ERP")
        before = erp.payload.get("available_qty", 0.0) if erp else 0.0
        after = result.get("new_schedule_date", before)
        systems["ERP"] = _entry(before, after, after, written_back=written_back)
        note = f"ERP 排产日期调整为 {after}（模拟）；真实 ERP 未回写"
    else:
        note = "只读核查，无写操作；各系统状态未变更"
        written_back = False

    return {
        "WMS": systems["WMS"],
        "ERP": systems["ERP"],
        "MES": systems["MES"],
        "SRM": systems["SRM"],
        "note": f"{note}；{_MOCK_NOTE}",
        "read_only": bool(rec.read_only),
    }


async def verify(state: AgentState, ctx: AgentContext) -> dict[str, Any]:
    """LangGraph 节点：执行后对账，并把状态推进到终态 completed。"""
    selected_rec = state.get("selected_rec")
    rec = find_recommendation(state, selected_rec) if selected_rec else None
    states = state.get("states") or {}
    verify_result = build_verify_result(rec, states, state.get("final_action_result"))

    current_status = state.get("status")
    next_status = "completed" if current_status == "executing" else current_status
    step = {"node": "verify", "output": {"verify_result": verify_result, "status": next_status}}
    return {
        "verify_result": verify_result,
        "status": next_status,
        "trace": list(state.get("trace") or []) + [step],
        "last_updated_at": now_utc(),
    }
