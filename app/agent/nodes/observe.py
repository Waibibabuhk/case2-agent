"""观察节点（说明书 §9.2 observe）。

- 规则补全四系统基础查询（ERP/WMS/MES/SRM），单系统失败标记 MISSING，不阻塞；
- LLM ReAct 仅做“只读查询规划”，且只能命中只读白名单工具，最多 llm_max_observe_steps 步；
- 所有读写都经过 Tool Gateway（不直接碰 adapter / JSON）。
"""

from __future__ import annotations

from typing import Any

from app.agent.context import AgentContext
from app.agent.llm_client import call_llm_checked
from app.agent.serialization import to_jsonable
from app.agent.validators import ObservationPlan, validate_observation_plan
from app.models.agent_state import AgentState
from app.models.domain import MaterialState, SourceStatus
from app.utils.timeutils import now_utc, parse_time_value

# 四系统基础查询（规则补全，永远执行）
BASE_QUERIES: list[tuple[str, str]] = [
    ("erp.get_kit_status", "ERP"),
    ("wms.get_physical_stock", "WMS"),
    ("mes.get_wip_status", "MES"),
    ("srm.get_lead_time", "SRM"),
]

_SYSTEM_BY_TOOL_PREFIX = {
    "erp.": "ERP",
    "wms.": "WMS",
    "mes.": "MES",
    "srm.": "SRM",
}

_RESERVED_KEYS = {"material_id", "system", "as_of", "source_status", "raw"}


def _material_state_from_tool_result(result: dict[str, Any], system: str) -> MaterialState:
    payload = {key: value for key, value in result.items() if key not in _RESERVED_KEYS}
    return MaterialState(
        material_id=str(result.get("material_id")),
        system=system,
        as_of=parse_time_value(result.get("as_of") or now_utc()),
        source_status=SourceStatus(result.get("source_status") or "fresh"),
        payload=payload,
        raw=dict(result),
    )


def _missing_state(material_id: str, system: str, error: str) -> MaterialState:
    return MaterialState(
        material_id=material_id,
        system=system,
        as_of=now_utc(),
        source_status=SourceStatus.MISSING,
        payload={},
        raw={"error": error, "system": system},
    )


def _system_for_tool(tool_name: str) -> str | None:
    for prefix, system in _SYSTEM_BY_TOOL_PREFIX.items():
        if tool_name.startswith(prefix):
            return system
    return None


async def observe(state: AgentState, ctx: AgentContext) -> dict[str, Any]:
    """LangGraph 节点：观察四系统状态。"""
    from app.gateway.executor import execute_tool

    material_id = state["material_id"]
    tool_ctx = ctx.tool_context(caller="agent.observe")

    llm_trace: list[dict] = list(state.get("llm_trace") or [])
    llm_mode = state.get("llm_mode", "rule_fallback")
    llm_error = state.get("llm_error")

    planned_steps: list[dict[str, Any]] = []
    if ctx.llm_enabled:
        payload = {
            "material_id": material_id,
            "trace_id": ctx.trace_id,
            "task_spec": to_jsonable(state.get("task_spec")) if state.get("task_spec") else None,
        }
        plan_result, mode = await call_llm_checked(ctx.llm, "plan_observation", payload, ObservationPlan, ctx.trace_id)
        if plan_result is not None:
            planned_steps = validate_observation_plan(
                plan_result,
                material_id=material_id,
                max_steps=int(ctx.config["llm_max_observe_steps"]),
            )
        llm_trace.append({"node": "plan_observation", "mode": mode, "steps": len(planned_steps)})
        if planned_steps:
            llm_mode = "llm"
        elif mode == "rule_fallback":
            llm_error = "LLM 观察规划失败，使用规则补全"

    observation_plan: list[dict[str, Any]] = []
    states: dict[str, MaterialState] = {}
    queried: set[str] = set()

    # 1) 规则补全四系统
    for tool_name, system in BASE_QUERIES:
        observation_plan.append(
            {"tool": tool_name, "args": {"material_id": material_id}, "reason": f"规则补全：确认 {system} 状态"}
        )
        try:
            result = await execute_tool(tool_name, {"material_id": material_id}, tool_ctx)
            states[system] = _material_state_from_tool_result(result, system)
        except Exception as exc:  # 单系统失败 → MISSING，不阻塞
            states[system] = _missing_state(material_id, system, str(exc))
        queried.add(tool_name)

    # 2) LLM 规划的附加只读查询
    for step in planned_steps:
        tool_name = step["tool"]
        if tool_name in queried:
            continue
        observation_plan.append(step)
        queried.add(tool_name)
        try:
            result = await execute_tool(tool_name, dict(step.get("args") or {"material_id": material_id}), tool_ctx)
            system = _system_for_tool(tool_name)
            if system:
                # 附加核查不覆盖基础状态，只补充到 raw / observation 里
                states[system].raw = {**states[system].raw, "extra_checks": {tool_name: result}}
        except Exception:
            continue

    step = {
        "node": "observe",
        "output": {
            "status": "running",
            "observation_plan": observation_plan,
            "states": {system: to_jsonable(value) for system, value in states.items()},
        },
    }
    return {
        "states": states,
        "observation_plan": observation_plan,
        "llm_mode": llm_mode,
        "llm_trace": llm_trace,
        "llm_error": llm_error,
        "trace": list(state.get("trace") or []) + [step],
        "last_updated_at": now_utc(),
    }
