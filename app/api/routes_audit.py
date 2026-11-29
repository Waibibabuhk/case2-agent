"""审计与只读追问 API（说明书 §12.3 / §8.3）。

追问必须只读：不写 checkpoint、不改 status、不调用任何写工具。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.agent import runtime
from app.agent.llm_client import build_llm_client, call_llm_checked
from app.agent.validators import AnswerOutput
from app.gateway.audit import read_trace
from app.errors import NotFound
from app.models.domain import CONFLICT_TYPE_ZH, SEVERITY_ZH

router = APIRouter(prefix="/audit", tags=["audit"])


class AskRequest(BaseModel):
    question: str


def _fallback_answer(state: dict[str, Any], question: str) -> tuple[str, list[str]]:
    conflicts = list(state.get("conflicts") or [])
    if not conflicts:
        return ("本 trace 没有检测到主冲突，规则事实层判定四系统状态一致或关键系统缺失。", [])
    lines = [f"共 {len(conflicts)} 项矛盾："]
    for conflict in conflicts:
        name = CONFLICT_TYPE_ZH.get(conflict.conflict_type, conflict.conflict_type)
        level = SEVERITY_ZH.get(conflict.severity.value, conflict.severity.value)
        elev = "（已因数据质量或供应商不可达提升）" if conflict.data_quality_warning else ""
        lines.append(f"- {name}：严重度{level}{elev}，{conflict.description}")
    lines.append("主冲突由规则事实层生成，大模型归因不改变严重度。")
    return ("\n".join(lines), [conflict.conflict_id for conflict in conflicts])


async def answer_question(trace_id: str, question: str) -> dict[str, Any]:
    """基于审计 trace 的只读追问（LLM + 规则 fallback）。"""
    try:
        state = runtime.get_state(trace_id)
    except NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    conflicts = list(state.get("conflicts") or [])
    payload = {
        "trace_id": trace_id,
        "question": question,
        "material_id": state.get("material_id"),
        "status": state.get("status"),
        "conflicts": [conflict.model_dump(mode="json") for conflict in conflicts],
        "conflict_hypotheses": [
            hypothesis.model_dump(mode="json") for hypothesis in state.get("conflict_hypotheses") or []
        ],
        "recommendations": [rec.model_dump(mode="json") for rec in state.get("recommendations") or []],
        "selected_rec": state.get("selected_rec"),
        "verify_result": state.get("verify_result"),
        "summary": state.get("summary"),
    }

    client = build_llm_client()
    result, mode = await call_llm_checked(client, "answer_question", payload, AnswerOutput, trace_id)
    if result is not None:
        known = {conflict.conflict_id for conflict in conflicts}
        answer = result.answer
        evidence = [ref for ref in result.evidence_refs if ref in known] or [c.conflict_id for c in conflicts]
    else:
        answer, evidence = _fallback_answer(state, question)
        mode = "rule_fallback"
    return {
        "trace_id": trace_id,
        "question": question,
        "answer": answer,
        "evidence_refs": evidence,
        "read_only": True,
        "llm_mode": mode,
    }


@router.get("/{trace_id}")
async def audit(trace_id: str) -> dict[str, Any]:
    try:
        state = runtime.get_state(trace_id)
    except NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    trace_rows = read_trace(trace_id)
    return {
        "trace_id": trace_id,
        "status": state.get("status"),
        "llm_mode": state.get("llm_mode"),
        "steps": state.get("trace") or [],
        "audit_log": trace_rows["audit_log"],
        "llm_call_log": trace_rows["llm_call_log"],
        "verify_result": state.get("verify_result"),
        "summary": state.get("summary"),
        "case_memory_refs": state.get("case_memory_refs") or [],
    }


@router.post("/{trace_id}/ask")
async def ask(trace_id: str, request: AskRequest) -> dict[str, Any]:
    return await answer_question(trace_id, request.question)
