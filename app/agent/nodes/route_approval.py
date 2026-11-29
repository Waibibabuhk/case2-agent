"""审批路由节点（说明书 §9.2 route_approval / §12.2 / §12.4）。

本节点只在用户 select 之后执行（见 DECISIONS：recommend 停在 waiting_selection）：
- manual_review → 直接 escalated，不调用工具、不创建写审批；
- 只读：高置信且无数据质量警告 → not_required（随后执行），否则 escalated；
- 写：低置信/数据质量警告 → escalated，否则创建 pending 审批并进入 waiting_approval。
LLM reasoning 只作证据，不改变分流。
"""

from __future__ import annotations

from typing import Any

from app.agent.context import AgentContext
from app.models.agent_state import AgentState
from app.models.domain import Recommendation
from app.utils.timeutils import now_utc


def find_recommendation(state: AgentState, rec_id: str) -> Recommendation | None:
    """在建议列表里按 rec_id 找建议（主/辅都查）。"""
    for rec in list(state.get("recommendations") or []) + list(state.get("auxiliary_recommendations") or []):
        if rec.rec_id == rec_id:
            return rec
    return None


async def route_approval(state: AgentState, ctx: AgentContext) -> dict[str, Any]:
    """LangGraph 节点：按规则把已选建议分流。"""
    selected_rec = state.get("selected_rec")
    rec = find_recommendation(state, selected_rec) if selected_rec else None
    conflicts = list(state.get("conflicts") or [])
    data_quality_warning = any(conflict.data_quality_warning for conflict in conflicts)
    llm_trace: list[dict] = list(state.get("llm_trace") or [])

    if state.get("manual_review"):
        reason = state.get("manual_review_reason") or "关键系统数据缺失，转人工复核"
        step = {"node": "route_approval", "output": {"status": "escalated", "reason": reason, "kind": "manual_review"}}
        return {
            "status": "escalated",
            "approval_status": "escalated",
            "route_kind": "escalated",
            "escalation_reason": reason,
            "error": None,
            "trace": list(state.get("trace") or []) + [step],
            "last_updated_at": now_utc(),
        }

    if rec is None:
        reason = f"未找到已选建议: {selected_rec}"
        step = {"node": "route_approval", "output": {"status": "failed", "error": reason}}
        return {
            "status": "failed",
            "route_kind": "escalated",
            "escalation_reason": reason,
            "error": reason,
            "trace": list(state.get("trace") or []) + [step],
            "last_updated_at": now_utc(),
        }

    decision = ctx.router.route(
        rec,
        conflicts=conflicts,
        data_quality_warning=data_quality_warning,
        manual_review=False,
        trace_id=ctx.trace_id,
    )

    if decision.kind == "pending" and decision.approval_request is not None:
        request = decision.approval_request
        step = {
            "node": "route_approval",
            "output": {
                "status": "waiting_approval",
                "kind": "pending",
                "approval_request_id": request.request_id,
                "approval_status": "pending",
                "tool_name": request.tool_name,
                "args": request.args,
                "args_hash": request.args_hash,
            },
        }
        return {
            "status": "waiting_approval",
            "approval_status": "pending",
            "approval_request_id": request.request_id,
            "route_kind": "pending",
            "trace": list(state.get("trace") or []) + [step],
            "last_updated_at": now_utc(),
        }

    if decision.kind == "not_required":
        step = {
            "node": "route_approval",
            "output": {
                "status": "executing",
                "kind": "not_required",
                "tool_name": rec.tool_name,
                "args": rec.tool_args,
            },
        }
        return {
            "status": "executing",
            "approval_status": "not_required",
            "route_kind": "not_required",
            "trace": list(state.get("trace") or []) + [step],
            "last_updated_at": now_utc(),
        }

    # escalated（低置信 / 数据质量警告 / 未知 action_type / 写工具不在白名单）
    reason = decision.reason or "审批路由转人工"
    step = {"node": "route_approval", "output": {"status": "escalated", "kind": "escalated", "reason": reason}}
    return {
        "status": "escalated",
        "approval_status": "escalated",
        "route_kind": "escalated",
        "escalation_reason": reason,
        "trace": list(state.get("trace") or []) + [step],
        "last_updated_at": now_utc(),
    }
