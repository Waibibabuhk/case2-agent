"""Agent API：触发诊断、查询状态、采纳建议（说明书 §12.3）。"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Agent API: run, chat, status and recommendation selection.
# --------------------------------------------------------------------------- #

from __future__ import annotations

import asyncio
import re
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.agent import runtime
from app.agent.llm_client import build_llm_client
from app.agent.nlu import parse_task
from app.agent.serialization import normalize_state  # noqa: F401  (文档用途)
from app.api.serializers import state_view
from app.approval.store import ApprovalStore
from app.config import CONFIG
from app.errors import ConflictError, NotFound
from app.models.domain import TaskIntent, TaskSpec

router = APIRouter(prefix="/agent", tags=["agent"])

_TRACE_RE = re.compile(r"T-\d{8}-\d{4}")
_background_tasks: set[asyncio.Task] = set()


class RunRequest(BaseModel):
    material_id: str
    session_id: str = "S-001"
    sync: bool = False


class ChatRequest(BaseModel):
    message: str
    session_id: str = "S-001"
    sync: bool = False


class SelectRequest(BaseModel):
    rec_id: str


def _spawn(coro) -> None:
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


async def _start_diagnose(material_id: str, task_spec: TaskSpec, *, sync: bool) -> dict[str, Any]:
    state = await runtime.create_run(material_id, task_spec=task_spec)
    trace_id = state["trace_id"]
    if sync:
        state = await runtime.run_diagnose(trace_id)
        return state_view(state)
    _spawn(runtime.run_diagnose(trace_id))
    return {
        "trace_id": trace_id,
        "status": "running",
        "task_spec": task_spec.model_dump(mode="json"),
    }


@router.post("/run")
async def run_agent(request: RunRequest) -> dict[str, Any]:
    """直接给定 material_id 触发诊断。"""
    task_spec = TaskSpec(
        session_id=request.session_id,
        material_id=request.material_id,
        intent=TaskIntent.DIAGNOSE,
        parse_source="api",
    )
    return await _start_diagnose(request.material_id, task_spec, sync=request.sync)


@router.post("/chat")
async def chat(request: ChatRequest) -> dict[str, Any]:
    """自然语言入口：LLM NLU 生成 TaskSpec；EXPLAIN/APPROVE 分别转追问与审批。"""
    client = build_llm_client()
    task_spec = await parse_task(client, request.message, request.session_id)

    if task_spec.intent is TaskIntent.EXPLAIN:
        trace_match = _TRACE_RE.search(request.message)
        if trace_match is None:
            raise HTTPException(status_code=400, detail="EXPLAIN 意图需要在消息中提供 trace_id（T-YYYYMMDD-0001）")
        from app.api.routes_audit import answer_question

        answer = await answer_question(trace_match.group(0), request.message)
        return {
            "trace_id": trace_match.group(0),
            "status": "completed",
            "intent": "explain",
            "task_spec": task_spec.model_dump(mode="json"),
            **answer,
        }

    if task_spec.intent is TaskIntent.APPROVE:
        trace_match = _TRACE_RE.search(request.message)
        if trace_match is None:
            raise HTTPException(status_code=400, detail="APPROVE 意图需要在消息中提供 trace_id")
        trace_id = trace_match.group(0)
        store = ApprovalStore(secret_key=CONFIG["SECRET_KEY"])
        pending = [item for item in store.list_pending() if item.trace_id == trace_id]
        if not pending:
            raise HTTPException(status_code=404, detail=f"trace {trace_id} 没有待审批请求")
        request_obj = store.approve(pending[0].request_id, approver="chat-user")
        state = await runtime.resume_after_decision(trace_id, request_obj.request_id, "approved")
        return {
            "trace_id": trace_id,
            "status": state.get("status"),
            "intent": "approve",
            "approval_request_id": request_obj.request_id,
            "task_spec": task_spec.model_dump(mode="json"),
            "agent": state_view(state),
        }

    if task_spec.material_id is None:
        raise HTTPException(
            status_code=422,
            detail={"message": "无法识别物料编号，请提供形如 MAT-001 的物料编号", "task_spec": task_spec.model_dump(mode="json")},
        )
    return await _start_diagnose(task_spec.material_id, task_spec, sync=request.sync)


@router.get("/{trace_id}")
async def get_agent(trace_id: str) -> dict[str, Any]:
    try:
        state = runtime.get_state(trace_id)
    except NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return state_view(state)


@router.post("/{trace_id}/select")
async def select(trace_id: str, request: SelectRequest) -> dict[str, Any]:
    try:
        state = await runtime.select_recommendation(trace_id, request.rec_id)
    except NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return state_view(state)
