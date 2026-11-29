"""审批 API（说明书 §12.3 / §12.4 / §10.2）。"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Approval API: approve, reject, cancel, escalate, retry.
# --------------------------------------------------------------------------- #

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.agent import runtime
from app.api.serializers import approval_view, state_view
from app.approval.store import ApprovalStore
from app.config import CONFIG
from app.errors import ConflictError, InvalidToken, NotFound

router = APIRouter(prefix="/approval", tags=["approval"])


class ApproveRequest(BaseModel):
    approver: str = "demo-approver"


class ReasonRequest(BaseModel):
    reason: str | None = None


def _store() -> ApprovalStore:
    return ApprovalStore(secret_key=CONFIG["SECRET_KEY"])


def _handle(exc: Exception) -> HTTPException:
    if isinstance(exc, NotFound):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, (ConflictError, InvalidToken)):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


@router.get("/pending")
async def pending() -> dict[str, Any]:
    items = _store().list_pending()
    return {"count": len(items), "items": [approval_view(item) for item in items]}


@router.post("/{request_id}/approve")
async def approve(request_id: str, payload: ApproveRequest | None = None) -> dict[str, Any]:
    store = _store()
    request = store.get(request_id)
    if request is None:
        raise HTTPException(status_code=404, detail=f"审批请求不存在: {request_id}")
    try:
        approved = store.approve(request_id, approver=(payload.approver if payload else "demo-approver"))
        state = await runtime.resume_after_decision(approved.trace_id, request_id, "approved")
    except Exception as exc:  # noqa: BLE001 - 统一映射为 HTTP 语义
        raise _handle(exc) from exc
    return {"request": approval_view(store.get(request_id) or approved), "agent": state_view(state)}


@router.post("/{request_id}/reject")
async def reject(request_id: str, payload: ReasonRequest | None = None) -> dict[str, Any]:
    store = _store()
    request = store.get(request_id)
    if request is None:
        raise HTTPException(status_code=404, detail=f"审批请求不存在: {request_id}")
    try:
        rejected = store.reject(request_id, reason=(payload.reason if payload else None))
        state = await runtime.resume_after_decision(
            rejected.trace_id, request_id, "rejected", reason=(payload.reason if payload else None)
        )
    except Exception as exc:  # noqa: BLE001
        raise _handle(exc) from exc
    return {"request": approval_view(store.get(request_id) or rejected), "agent": state_view(state)}


@router.post("/{request_id}/cancel")
async def cancel(request_id: str) -> dict[str, Any]:
    store = _store()
    request = store.get(request_id)
    if request is None:
        raise HTTPException(status_code=404, detail=f"审批请求不存在: {request_id}")
    try:
        store.cancel(request_id)
        state = runtime.cancel_selection(request.trace_id)
    except Exception as exc:  # noqa: BLE001
        raise _handle(exc) from exc
    return {"request": approval_view(store.get(request_id) or request), "agent": state_view(state)}


@router.post("/{request_id}/escalate")
async def escalate(request_id: str, payload: ReasonRequest | None = None) -> dict[str, Any]:
    store = _store()
    request = store.get(request_id)
    if request is None:
        raise HTTPException(status_code=404, detail=f"审批请求不存在: {request_id}")
    try:
        escalated = store.escalate(request_id, reason=(payload.reason if payload else None))
        state = await runtime.resume_after_decision(
            escalated.trace_id, request_id, "escalated", reason=(payload.reason if payload else None)
        )
    except Exception as exc:  # noqa: BLE001
        raise _handle(exc) from exc
    return {"request": approval_view(store.get(request_id) or escalated), "agent": state_view(state)}


@router.post("/{request_id}/retry")
async def retry(request_id: str) -> dict[str, Any]:
    store = _store()
    request = store.get(request_id)
    if request is None:
        raise HTTPException(status_code=404, detail=f"审批请求不存在: {request_id}")
    try:
        state = await runtime.retry_execution(request_id)
    except Exception as exc:  # noqa: BLE001
        raise _handle(exc) from exc
    updated = store.get(request_id)
    return {
        "request": approval_view(updated) if updated is not None else None,
        "agent": state_view(state),
    }
