"""Agent 运行时编排（说明书 §6.4 / §9.1 / §12）。

职责：
- 生成 trace_id / task_id，创建 checkpoint；
- 组织三段状态机（diagnose / after_select / after_approve）并把 state 持久化到 agent_checkpoint；
- 审批恢复（resume_agent）按 trace_id 加锁，只恢复一次，且不重跑 observe；
- 对外提供 get_state / select / resume / retry 等用例级方法供 API 调用。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Trace ids, checkpoint persistence, graph execution and
# - approval resume; resume never re-runs observation.
# --------------------------------------------------------------------------- #

from __future__ import annotations

import asyncio
import json
import random
import string
from datetime import datetime, timezone
from typing import Any

from app.agent.context import AgentContext
from app.agent.graph import (
    build_after_approve_graph,
    build_after_select_graph,
    build_diagnose_graph,
    build_reflect_only_graph,
)
from app.agent.llm_client import build_llm_client
from app.agent.serialization import normalize_state, state_to_json
from app.approval.router import ApprovalRouter
from app.approval.store import ApprovalStore
from app.config import CONFIG, ensure_data_dirs, validate_startup_config
from app.db import connect, init_db
from app.errors import ConflictError, NotFound
from app.memory.case_store import CaseStore
from app.models.agent_state import AgentState, empty_state
from app.models.domain import TaskSpec
from app.models.master_data import MockMasterData, load_master_data
from app.utils.timeutils import now_utc

_UTC = timezone.utc
_runtime_lock = asyncio.Lock()


# --------------------------------------------------------------------------- #
# 初始化
# --------------------------------------------------------------------------- #


def bootstrap() -> None:
    """启动时初始化：目录、DB、配置一致性校验。"""
    ensure_data_dirs()
    init_db()
    validate_startup_config()


def _master_data() -> MockMasterData:
    return load_master_data()


def create_context(trace_id: str, *, task_spec: TaskSpec | None = None) -> AgentContext:
    store = ApprovalStore(secret_key=CONFIG["SECRET_KEY"])
    router = ApprovalRouter(store=store)
    case_store = CaseStore(
        enabled=bool(CONFIG["case_memory_enabled"]),
        top_k=int(CONFIG["case_memory_top_k"]),
    )
    return AgentContext(
        trace_id=trace_id,
        master=_master_data(),
        llm=build_llm_client(),
        approval_store=store,
        router=router,
        case_store=case_store,
        config=dict(CONFIG),
    )


# --------------------------------------------------------------------------- #
# ID 生成
# --------------------------------------------------------------------------- #


def _today() -> str:
    return datetime.now(_UTC).strftime("%Y%m%d")


def _next_trace_id() -> str:
    date_part = _today()
    with connect() as conn:
        rows = conn.execute(
            "SELECT trace_id FROM agent_checkpoint WHERE trace_id LIKE ?", (f"T-{date_part}-%",)
        ).fetchall()
    used = set()
    for row in rows:
        suffix = row["trace_id"].rsplit("-", 1)[-1]
        if suffix.isdigit():
            used.add(int(suffix))
    sequence = 1
    while sequence in used:
        sequence += 1
    return f"T-{date_part}-{sequence:04d}"


def _next_task_id() -> str:
    suffix = "".join(random.choices(string.digits, k=4))
    return f"TASK-{_today()}-{suffix}"


# --------------------------------------------------------------------------- #
# Checkpoint
# --------------------------------------------------------------------------- #


def save_checkpoint(state: AgentState) -> None:
    trace_id = state["trace_id"]
    state["last_updated_at"] = now_utc()
    with connect() as conn:
        conn.execute(
            "INSERT INTO agent_checkpoint (trace_id, state_json, resume_lock, updated_at)"
            " VALUES (?, ?, 0, ?)"
            " ON CONFLICT(trace_id) DO UPDATE SET state_json=excluded.state_json, updated_at=excluded.updated_at",
            (trace_id, state_to_json(state), now_utc().isoformat()),
        )


def load_checkpoint(trace_id: str) -> AgentState | None:
    with connect() as conn:
        row = conn.execute("SELECT state_json FROM agent_checkpoint WHERE trace_id=?", (trace_id,)).fetchone()
    if row is None:
        return None
    return normalize_state(json.loads(row["state_json"]))


def get_state(trace_id: str) -> AgentState:
    state = load_checkpoint(trace_id)
    if state is None:
        raise NotFound(f"trace 不存在: {trace_id}")
    return state


def acquire_resume_lock(trace_id: str) -> bool:
    """原子加锁：同一 trace 同时只允许一个恢复流程。"""
    with connect() as conn:
        cursor = conn.execute(
            "UPDATE agent_checkpoint SET resume_lock=1 WHERE trace_id=? AND resume_lock=0",
            (trace_id,),
        )
        return cursor.rowcount == 1


def release_resume_lock(trace_id: str) -> None:
    with connect() as conn:
        conn.execute("UPDATE agent_checkpoint SET resume_lock=0 WHERE trace_id=?", (trace_id,))


# --------------------------------------------------------------------------- #
# 图执行
# --------------------------------------------------------------------------- #


async def _run_graph(graph, state: AgentState) -> AgentState:
    raw = await graph.ainvoke(dict(state))
    merged = normalize_state(raw)
    save_checkpoint(merged)
    return merged


async def run_diagnose(trace_id: str) -> AgentState:
    """执行诊断子图（由 API 异步触发）。"""
    async with _runtime_lock:
        state = get_state(trace_id)
        ctx = create_context(trace_id, task_spec=state.get("task_spec"))
        graph = build_diagnose_graph(ctx)
        state = await _run_graph(graph, state)
        return state


async def create_run(material_id: str, *, task_spec: TaskSpec | None = None) -> AgentState:
    """创建一次诊断运行（返回 running 状态）；调用方负责异步触发 run_diagnose。"""
    trace_id = _next_trace_id()
    state = empty_state(trace_id, _next_task_id(), material_id, task_spec)
    if task_spec is not None:
        state["task_spec"] = task_spec
        state["status"] = "running"
    save_checkpoint(state)
    return state


async def select_recommendation(trace_id: str, rec_id: str) -> AgentState:
    """用户采纳建议：waiting_selection → route_approval →（执行/审批/转人工）。"""
    state = get_state(trace_id)
    if state.get("status") != "waiting_selection":
        raise ConflictError(f"当前状态 {state.get('status')} 不允许选择建议，请先 cancel 旧审批")
    if state.get("selected_rec"):
        raise ConflictError("已有已选建议，如需改选请先 cancel 旧审批")
    all_recs = list(state.get("recommendations") or []) + list(state.get("auxiliary_recommendations") or [])
    if not any(rec.rec_id == rec_id for rec in all_recs):
        raise NotFound(f"建议不存在: {rec_id}")

    state["selected_rec"] = rec_id
    save_checkpoint(state)
    ctx = create_context(trace_id, task_spec=state.get("task_spec"))
    graph = build_after_select_graph(ctx)
    return await _run_graph(graph, state)


async def resume_after_decision(
    trace_id: str,
    request_id: str,
    decision: str,
    *,
    reason: str | None = None,
) -> AgentState:
    """审批结果恢复：approved→执行；rejected/escalated→复盘收尾。"""
    # English: only one resume worker per trace; concurrent resumes return 409.
    if not acquire_resume_lock(trace_id):
        raise ConflictError("该 trace 正在恢复中，请稍后重试")
    try:
        state = get_state(trace_id)
        state["approval_request_id"] = request_id
        state["approval_status"] = decision
        if decision == "approved":
            state["status"] = "executing"
            ctx = create_context(trace_id)
            graph = build_after_approve_graph(ctx)
        elif decision in {"rejected", "escalated"}:
            state["status"] = decision
            if reason:
                state["escalation_reason"] = reason
            ctx = create_context(trace_id)
            graph = build_reflect_only_graph(ctx)
        else:
            raise ConflictError(f"不支持的审批决策: {decision}")
        save_checkpoint(state)
        return await _run_graph(graph, state)
    finally:
        release_resume_lock(trace_id)


async def retry_execution(request_id: str) -> AgentState:
    """失败重试：retry 签发新 token 后重跑 execute_write → verify → reflect（幂等键保持不变）。"""
    store = ApprovalStore(secret_key=CONFIG["SECRET_KEY"])
    request = store.get(request_id)
    if request is None:
        raise NotFound(f"审批请求不存在: {request_id}")
    store.retry(request_id)
    return await resume_after_decision(request.trace_id, request_id, "approved")


def cancel_selection(trace_id: str) -> AgentState:
    """取消旧审批并回退 waiting_selection（清空 selected_rec，说明书 §12.4）。"""
    state = get_state(trace_id)
    if state.get("status") not in {"waiting_approval", "waiting_selection"}:
        raise ConflictError(f"当前状态 {state.get('status')} 不允许取消")
    state["selected_rec"] = None
    state["approval_request_id"] = None
    state["approval_status"] = "cancelled"
    state["status"] = "waiting_selection"
    save_checkpoint(state)
    return state
