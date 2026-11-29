"""复盘节点（说明书 §9.2 reflect / §9.6）。

- LLM 复盘 + 模板 fallback；LLM 只影响措辞，不改 status/action；
- CaseMemory 仅在终态 completed/rejected/escalated/failed 写入；
- cancelled → 回退 waiting_selection（不写记忆）。
"""

from __future__ import annotations

from typing import Any

from app.agent.context import AgentContext
from app.agent.llm_client import call_llm_checked
from app.agent.nodes.route_approval import find_recommendation
from app.agent.validators import ReflectOutput
from app.models.agent_state import AgentState
from app.models.domain import CONFLICT_TYPE_ZH, CaseMemory
from app.utils.timeutils import now_utc

_TERMINAL_STATUSES = {"completed", "rejected", "escalated", "failed"}

_TEMPLATE_BY_STATUS: dict[str, str] = {
    "completed": "问题已按建议处理完成",
    "rejected": "用户拒绝了建议，未执行任何写操作",
    "escalated": "转人工复核，未执行写操作",
    "failed": "执行失败，可重试或转人工",
}


def _template_summary(state: AgentState, *, status: str, outcome: str) -> str:
    conflicts = list(state.get("conflicts") or [])
    recommendations = list(state.get("recommendations") or [])
    auxiliary = list(state.get("auxiliary_recommendations") or [])
    selected_rec = state.get("selected_rec")
    rec = find_recommendation(state, selected_rec) if selected_rec else None
    conflict_types = "、".join(
        sorted({CONFLICT_TYPE_ZH.get(conflict.conflict_type, "其他矛盾") for conflict in conflicts})
    ) or "无"
    action_desc = "未执行动作"
    if rec is not None:
        action_desc = f"采纳建议 {rec.rec_id} 并执行"
    if status == "escalated" and state.get("escalation_reason"):
        action_desc = f"转人工：{state.get('escalation_reason')}"
    return (
        f"矛盾 {len(conflicts)} 项（{conflict_types}）；大模型归因 "
        f"{len(state.get('conflict_hypotheses') or [])} 条，主建议 {len(recommendations)} 条、"
        f"辅助核查 {len(auxiliary)} 条；{action_desc}；最终状态：{_TEMPLATE_BY_STATUS.get(status, status)}。"
    )


async def reflect(state: AgentState, ctx: AgentContext) -> dict[str, Any]:
    """LangGraph 节点：复盘 + 终态写案例记忆。"""
    current_status = state.get("status") or "running"
    approval_status = state.get("approval_status")
    conflicts = list(state.get("conflicts") or [])
    material_id = state["material_id"]

    # cancelled 回退等待选择，不写记忆；无矛盾且非转人工 → completed
    if approval_status == "cancelled":
        status = "waiting_selection"
    elif not conflicts and current_status not in _TERMINAL_STATUSES:
        status = "escalated" if state.get("manual_review") else "completed"
    elif current_status not in _TERMINAL_STATUSES and not state.get("selected_rec"):
        status = "waiting_selection"
    else:
        status = current_status

    outcome = status if status in _TERMINAL_STATUSES else None
    llm_trace: list[dict] = list(state.get("llm_trace") or [])
    llm_mode = state.get("llm_mode", "rule_fallback")
    summary = ""
    llm_error = state.get("llm_error")

    if ctx.llm_enabled:
        payload = {
            "material_id": material_id,
            "trace_id": ctx.trace_id,
            "status": status,
            "conflicts": [conflict.model_dump(mode="json") for conflict in conflicts],
            "selected_rec": state.get("selected_rec"),
            "final_action_result": state.get("final_action_result"),
            "verify_result": state.get("verify_result"),
            "approval_status": approval_status,
        }
        result, mode = await call_llm_checked(ctx.llm, "reflect", payload, ReflectOutput, ctx.trace_id)
        if result is not None:
            summary = result.summary
            llm_mode = "llm"
        else:
            llm_error = llm_error or "LLM 复盘失败，使用模板复盘"
        llm_trace.append({"node": "reflect", "mode": mode})
    if not summary:
        summary = _template_summary(state, status=status, outcome=outcome or status)

    case_memory_refs = list(state.get("case_memory_refs") or [])
    case_memory: CaseMemory | None = None
    if outcome is not None and ctx.case_store is not None and ctx.config.get("case_memory_enabled", True):
        selected_rec = state.get("selected_rec")
        rec = find_recommendation(state, selected_rec) if selected_rec else None
        memory = ctx.case_store.build_memory(
            material_id=material_id,
            conflict_types=sorted({conflict.conflict_type for conflict in conflicts}),
            selected_action=rec.action_type if rec is not None else None,
            outcome=outcome,
            summary=summary,
        )
        case_memory = ctx.case_store.save(memory)
        case_memory_refs = [*case_memory_refs, memory.case_id]

    step = {
        "node": "reflect",
        "output": {
            "summary": summary,
            "status": status,
            "case_memory_refs": case_memory_refs,
        },
    }
    result_update: dict[str, Any] = {
        "status": status,
        "summary": summary,
        "case_memory_refs": case_memory_refs,
        "llm_mode": llm_mode,
        "llm_trace": llm_trace,
        "llm_error": llm_error,
        "trace": list(state.get("trace") or []) + [step],
        "last_updated_at": now_utc(),
    }
    if case_memory is not None:
        result_update["case_memory"] = case_memory.model_dump(mode="json")
    return result_update
