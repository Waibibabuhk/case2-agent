"""执行节点（说明书 §9.2 execute_write / §8.2 / §10.2）。

- 只读建议：select 后直接执行（not_required），无需审批；
- 写建议：必须 approval_status=="approved" 且拿到一次性 token，args_hash 三处一致；
- 执行失败 → failed + token retryable（可 /approval/{id}/retry），不消费 token。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Executes only an approved write recommendation and checks
# - argument hashes before calling the tool gateway.
# --------------------------------------------------------------------------- #

from __future__ import annotations

from typing import Any

from app.agent.context import AgentContext
from app.agent.nodes.route_approval import find_recommendation
from app.models.agent_state import AgentState
from app.utils.timeutils import now_utc
from app.utils.hashutils import args_hash


async def execute_selected(state: AgentState, ctx: AgentContext) -> dict[str, Any]:
    """LangGraph 节点：执行已选建议（只读或写操作）。"""
    from app.gateway.executor import execute_tool

    selected_rec = state.get("selected_rec")
    rec = find_recommendation(state, selected_rec) if selected_rec else None
    trace = list(state.get("trace") or [])

    if rec is None or rec.tool_name is None:
        error = f"无法执行：未找到有效建议 {selected_rec}"
        trace.append({"node": "execute_write", "output": {"status": "failed", "error": error}})
        return {
            "status": "failed",
            "error": error,
            "route_kind": "escalated",
            "escalation_reason": error,
            "trace": trace,
            "last_updated_at": now_utc(),
        }

    # ---- 只读建议：直接执行 ----
    if rec.read_only:
        tool_ctx = ctx.tool_context(caller="agent.execute_readonly")
        try:
            result = await execute_tool(rec.tool_name, dict(rec.tool_args), tool_ctx)
        except Exception as exc:
            error = f"只读核查执行失败: {exc}"
            trace.append({"node": "execute_write", "output": {"status": "failed", "error": error}})
            return {
                "status": "failed",
                "error": error,
                "route_kind": "escalated",
                "escalation_reason": error,
                "trace": trace,
                "last_updated_at": now_utc(),
            }
        trace.append(
            {
                "node": "execute_tool",
                "output": {"tool": rec.tool_name, "args": rec.tool_args, "result": result, "read_only": True},
            }
        )
        return {
            "status": "executing",
            "approval_status": "not_required",
            "final_action_result": result,
            "trace": trace,
            "last_updated_at": now_utc(),
        }

    # ---- 写建议：必须 approved + token ----
    request_id = state.get("approval_request_id")
    approval_status = state.get("approval_status")
    # English: writes are impossible without an approved request id.
    if approval_status != "approved" or not request_id:
        error = f"写操作未获审批：approval_status={approval_status}, request_id={request_id}"
        trace.append({"node": "execute_write", "output": {"status": "failed", "error": error}})
        return {
            "status": "failed",
            "error": error,
            "route_kind": "escalated",
            "escalation_reason": error,
            "trace": trace,
            "last_updated_at": now_utc(),
        }

    token, expires_at = ctx.approval_store.issue_token(request_id)
    request = ctx.approval_store.get(request_id)
    expected_hash = args_hash(rec.tool_name, dict(rec.tool_args))
    if (
        request is None
        or request.args_hash != expected_hash
        or args_hash(request.tool_name, request.args) != expected_hash
    ):
        # 三处 args_hash 必须一致（Recommendation / ApprovalRequest / execute_tool）
        error = "args_hash 不一致，拒绝执行写操作"
        trace.append({"node": "execute_write", "output": {"status": "failed", "error": error}})
        return {
            "status": "failed",
            "error": error,
            "route_kind": "escalated",
            "escalation_reason": error,
            "trace": trace,
            "last_updated_at": now_utc(),
        }

    tool_ctx = ctx.tool_context(
        approval_request_id=request_id,
        approval_token=token,
        caller="agent.execute_write",
    )
    try:
        result = await execute_tool(rec.tool_name, dict(rec.tool_args), tool_ctx)
    except Exception as exc:
        error = f"写操作执行失败: {exc}"
        trace.append(
            {
                "node": "execute_write",
                "output": {"status": "failed", "error": error, "tool": rec.tool_name, "retryable": True},
            }
        )
        return {
            "status": "failed",
            "approval_status": "approved",
            "error": error,
            "route_kind": "escalated",
            "escalation_reason": error,
            "trace": trace,
            "last_updated_at": now_utc(),
        }

    trace.append(
        {
            "node": "execute_write",
            "output": {
                "status": "executing",
                "approval_status": "approved",
                "tool": rec.tool_name,
                "args": rec.tool_args,
                "result": result,
            },
        }
    )
    return {
        "status": "executing",
        "approval_status": "approved",
        "final_action_result": result,
        "error": None,
        "trace": trace,
        "last_updated_at": now_utc(),
    }
