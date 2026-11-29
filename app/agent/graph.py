"""LangGraph 状态机装配（说明书 §9.1）。

三段可独立恢复的子图，保证“审批恢复从 route_approval 之后继续，不重跑 observe”：
1. diagnose：observe → detect_conflict → cross_validate → recommend；
2. after_select：route_approval →（execute_tool / execute_write → verify）→ reflect；
3. after_approve：execute_write → verify → reflect。

每个节点都以闭包绑定 AgentContext（trace_id / LLM / 审批 store 等），
LangGraph 只负责状态合并与条件边路由。
"""

from __future__ import annotations

from typing import Any, Callable, Awaitable

from langgraph.graph import END, START, StateGraph

from app.agent.context import AgentContext
from app.agent.nodes.cross_validate import cross_validate
from app.agent.nodes.detect_conflict import detect_conflict
from app.agent.nodes.execute_write import execute_selected
from app.agent.nodes.observe import observe
from app.agent.nodes.recommend import recommend
from app.agent.nodes.reflect import reflect
from app.agent.nodes.route_approval import route_approval
from app.agent.nodes.verify import verify
from app.models.agent_state import AgentState

NodeFn = Callable[[AgentState, AgentContext], Awaitable[dict[str, Any]]]


def _bind(node: NodeFn, ctx: AgentContext) -> Callable[[AgentState], Awaitable[dict[str, Any]]]:
    async def bound(state: AgentState) -> dict[str, Any]:
        return await node(state, ctx)

    bound.__name__ = node.__name__
    return bound


def _route_after_detect(state: AgentState) -> str:
    return "cross_validate"


def _route_after_cross(state: AgentState) -> str:
    if state.get("manual_review"):
        return "reflect"
    if not state.get("conflicts"):
        return "reflect"
    return "recommend"


def _route_after_route_approval(state: AgentState) -> str:
    kind = state.get("route_kind")
    if kind == "pending":
        return END
    if kind == "not_required":
        return "execute_selected"
    return "reflect"


def build_diagnose_graph(ctx: AgentContext):
    """诊断子图：observe → detect_conflict → cross_validate → recommend / reflect。"""
    graph = StateGraph(AgentState)
    graph.add_node("observe", _bind(observe, ctx))
    graph.add_node("detect_conflict", _bind(detect_conflict, ctx))
    graph.add_node("cross_validate", _bind(cross_validate, ctx))
    graph.add_node("recommend", _bind(recommend, ctx))
    graph.add_node("reflect", _bind(reflect, ctx))

    graph.add_edge(START, "observe")
    graph.add_edge("observe", "detect_conflict")
    graph.add_conditional_edges(
        "detect_conflict",
        _route_after_detect,
        {"cross_validate": "cross_validate"},
    )
    graph.add_conditional_edges(
        "cross_validate",
        _route_after_cross,
        {"recommend": "recommend", "reflect": "reflect"},
    )
    graph.add_edge("recommend", END)
    graph.add_edge("reflect", END)
    return graph.compile()


def build_after_select_graph(ctx: AgentContext):
    """select 之后的子图：审批路由 → 执行 → 对账 → 复盘。"""
    graph = StateGraph(AgentState)
    graph.add_node("route_approval", _bind(route_approval, ctx))
    graph.add_node("execute_selected", _bind(execute_selected, ctx))
    graph.add_node("verify", _bind(verify, ctx))
    graph.add_node("reflect", _bind(reflect, ctx))

    graph.add_edge(START, "route_approval")
    graph.add_conditional_edges(
        "route_approval",
        _route_after_route_approval,
        {
            END: END,
            "execute_selected": "execute_selected",
            "reflect": "reflect",
        },
    )
    graph.add_edge("execute_selected", "verify")
    graph.add_edge("verify", "reflect")
    graph.add_edge("reflect", END)
    return graph.compile()


def build_after_approve_graph(ctx: AgentContext):
    """审批通过后的恢复子图：不重跑 observe，只执行 → 对账 → 复盘。"""
    graph = StateGraph(AgentState)
    graph.add_node("execute_selected", _bind(execute_selected, ctx))
    graph.add_node("verify", _bind(verify, ctx))
    graph.add_node("reflect", _bind(reflect, ctx))

    graph.add_edge(START, "execute_selected")
    graph.add_edge("execute_selected", "verify")
    graph.add_edge("verify", "reflect")
    graph.add_edge("reflect", END)
    return graph.compile()


def build_reflect_only_graph(ctx: AgentContext):
    """reject / escalate 恢复：直接复盘收尾，不执行工具。"""
    graph = StateGraph(AgentState)
    graph.add_node("reflect", _bind(reflect, ctx))
    graph.add_edge(START, "reflect")
    graph.add_edge("reflect", END)
    return graph.compile()
