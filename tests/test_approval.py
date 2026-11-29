"""审批层单测：token 签名/过期/绑定、ApprovalStore 状态机、ApprovalRouter 规则分流。

覆盖说明书 §9.2 route_approval、§10.1 ApprovalRequest、§10.2 Token 机制、
§12.2 status 映射、§12.4 cancel 约束、§6.5 args_hash。

每个用例前后调用 ``app.db.reset_db()``，与本地 data/case2.db 隔离。
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from app.approval.router import ApprovalRouter, RoutingDecision
from app.approval.store import ApprovalStore
from app.approval.token import sign_token, verify_token
from app.config import CONFIG
from app.db import connect, reset_db
from app.errors import ConflictError, InvalidToken, NotFound
from app.models.domain import (
    ApprovalRequest,
    Conflict,
    MaterialState,
    Recommendation,
    SourceStatus,
)
from app.models.tools import ACTION_TYPES
from app.utils.hashutils import args_hash

SECRET = "unit-test-secret"
BASE = datetime(2026, 11, 20, 9, 0, 0, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- #
# 夹具与构造器
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _isolated_db():
    """每个用例使用独立数据库文件，避免与本地 data/case2.db 互相污染。"""
    reset_db()
    yield
    reset_db()


@pytest.fixture()
def store() -> ApprovalStore:
    return ApprovalStore(secret_key=SECRET)


def _future_iso(minutes: int = 5) -> str:
    return (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()


def _past_iso(minutes: int = 5) -> str:
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()


def _default_args(action_type: str) -> dict:
    if action_type == "cross_warehouse_transfer":
        return {"from_warehouse": "WH-B", "to_warehouse": "WH-A", "material_id": "MAT-001", "qty": 40}
    if action_type == "escalate_supplier":
        return {"po_id": "PO-2001", "supplier_id": "SUP-001", "material_id": "MAT-001", "target_date": "2026-11-25"}
    if action_type == "expedite_wip":
        return {
            "work_order_id": "WO-3001",
            "material_id": "MAT-001",
            "new_expected_completion": "2026-11-24",
        }
    if action_type == "delay_schedule":
        return {"order_id": "SO-1001", "material_id": "MAT-001", "new_schedule_date": "2026-11-25"}
    return {"material_id": "MAT-001"}


def _make_rec(
    action_type: str = "cross_warehouse_transfer",
    *,
    rec_id: str = "R-001",
    confidence: float = 0.82,
    tool_args: dict | None = None,
    tool_name: str | None = None,
    read_only: bool | None = None,
    requires_approval: bool | None = None,
) -> Recommendation:
    """按 9.4 白名单构造一条合法 Recommendation（默认测试数据 MAT-001）。"""
    spec = ACTION_TYPES.get(action_type)
    resolved_tool = spec.tool_name if spec is not None else None
    return Recommendation(
        rec_id=rec_id,
        action_type=action_type,
        tool_name=resolved_tool if tool_name is None else tool_name,
        tool_args=_default_args(action_type) if tool_args is None else tool_args,
        read_only=bool(spec.read_only) if spec is not None and read_only is None else bool(read_only),
        description="测试建议",
        impact_scope="订单 SO-1001",
        confidence=confidence,
        evidence_refs=["C-planned_vs_physical-MAT-001"],
        risk_level=(spec.risk_level if spec is not None and spec.risk_level else "low"),
        requires_approval=(
            spec.requires_approval
            if spec is not None and requires_approval is None
            else bool(requires_approval)
        ),
        source="rule",
        reasoning="测试用 LLM/规则理由",
        expected_effect="测试预期效果",
    )


def _make_state(system: str, payload: dict | None = None) -> MaterialState:
    return MaterialState(
        material_id="MAT-001",
        system=system,
        as_of=BASE,
        source_status=SourceStatus.FRESH,
        payload=payload if payload is not None else {"material_id": "MAT-001"},
    )


def _make_conflict(
    *,
    conflict_id: str = "C-planned_vs_physical-MAT-001",
    data_quality_warning: bool = False,
) -> Conflict:
    return Conflict(
        conflict_id=conflict_id,
        material_id="MAT-001",
        conflict_type="planned_vs_physical",
        severity="high",
        description="ERP 判齐套，WMS 实物可拣为 0",
        evidence=[_make_state("ERP"), _make_state("WMS")],
        data_quality_warning=data_quality_warning,
        earliest_available_time=BASE + timedelta(days=5),
    )


def _make_request(
    *,
    rec: Recommendation | None = None,
    request_id: str | None = None,
    trace_id: str = "T-001",
    created_at: datetime | None = None,
    expires_at: datetime | None = None,
    args_hash_value: str | None = None,
) -> ApprovalRequest:
    rec = rec if rec is not None else _make_rec()
    tool_name = rec.tool_name or "wms.transfer_stock"
    args = dict(rec.tool_args)
    created = created_at if created_at is not None else datetime.now(timezone.utc)
    expires = expires_at if expires_at is not None else created + timedelta(minutes=5)
    return ApprovalRequest(
        request_id=request_id if request_id is not None else str(uuid.uuid4()),
        trace_id=trace_id,
        tool_name=tool_name,
        args=args,
        args_hash=args_hash(tool_name, args) if args_hash_value is None else args_hash_value,
        evidence=[{"conflict_id": "C-planned_vs_physical-MAT-001", "systems": ["ERP", "WMS"], "summary": "测试证据"}],
        recommendation=rec,
        llm_reasoning="测试归因",
        status="pending",
        execution_state="idle",
        retry_count=0,
        idempotency_key=None,
        approver=None,
        reason=None,
        created_at=created,
        expires_at=expires,
    )


def _approved(store: ApprovalStore) -> tuple[ApprovalRequest, str, str]:
    """创建 → 审批 → 签发 token；返回 (request, token, expires_at_iso)。"""
    request = store.create(_make_request())
    approved = store.approve(request.request_id, approver="alice")
    token, expires_at_iso = store.issue_token(approved.request_id)
    return approved, token, expires_at_iso


def _set_expires_at(request_id: str, expires_at_iso: str) -> None:
    """测试辅助：直接改过期时间，模拟长时间等待 / TTL 超时。"""
    with connect() as conn:
        conn.execute(
            "UPDATE approval_request SET expires_at=? WHERE request_id=?",
            (expires_at_iso, request_id),
        )


# --------------------------------------------------------------------------- #
# token.py：签名 / 篡改 / 绑定 / 过期
# --------------------------------------------------------------------------- #


def test_token_sign_verify_roundtrip():
    expires = _future_iso()
    token = sign_token(SECRET, "wms.transfer_stock", "hash-1", "REQ-1", expires)
    assert token == sign_token(SECRET, "wms.transfer_stock", "hash-1", "REQ-1", expires)
    assert len(token) == 64
    assert verify_token(SECRET, token, "wms.transfer_stock", "hash-1", "REQ-1", expires) is True


def test_token_expires_normalization_keeps_z_and_offset_equivalent():
    """`Z` 与 `+00:00` 表示同一时刻，签名必须一致（UTC 规范化）。"""
    with_offset = _future_iso()
    with_z = with_offset.replace("+00:00", "Z")
    token_offset = sign_token(SECRET, "erp.adjust_schedule", "h", "REQ-1", with_offset)
    token_z = sign_token(SECRET, "erp.adjust_schedule", "h", "REQ-1", with_z)
    assert token_offset == token_z
    assert verify_token(SECRET, token_offset, "erp.adjust_schedule", "h", "REQ-1", with_z) is True


def test_token_rejects_tampered_value():
    expires = _future_iso()
    token = sign_token(SECRET, "wms.transfer_stock", "hash-1", "REQ-1", expires)
    tampered = token[:-1] + ("0" if token[-1] != "0" else "1")
    assert verify_token(SECRET, tampered, "wms.transfer_stock", "hash-1", "REQ-1", expires) is False


@pytest.mark.parametrize(
    ("tool_name", "args_hash_value", "request_id", "secret"),
    [
        ("erp.adjust_schedule", "hash-1", "REQ-1", SECRET),  # 工具被换
        ("wms.transfer_stock", "hash-2", "REQ-1", SECRET),  # 参数被换
        ("wms.transfer_stock", "hash-1", "REQ-2", SECRET),  # 请求被换
        ("wms.transfer_stock", "hash-1", "REQ-1", "other-secret"),  # secret 被换
    ],
)
def test_token_rejects_parameter_binding_changes(tool_name, args_hash_value, request_id, secret):
    expires = _future_iso()
    token = sign_token(SECRET, "wms.transfer_stock", "hash-1", "REQ-1", expires)
    assert verify_token(secret, token, tool_name, args_hash_value, request_id, expires) is False


def test_token_rejects_expired_and_malformed():
    past = _past_iso()
    expired_token = sign_token(SECRET, "wms.transfer_stock", "hash-1", "REQ-1", past)
    assert verify_token(SECRET, expired_token, "wms.transfer_stock", "hash-1", "REQ-1", past) is False
    future = _future_iso()
    valid = sign_token(SECRET, "wms.transfer_stock", "hash-1", "REQ-1", future)
    assert verify_token(SECRET, "", "wms.transfer_stock", "hash-1", "REQ-1", future) is False
    assert verify_token(SECRET, valid, "wms.transfer_stock", "hash-1", "REQ-1", "not-a-date") is False


# --------------------------------------------------------------------------- #
# ApprovalStore：创建 / 查询
# --------------------------------------------------------------------------- #


def test_create_and_get_roundtrip(store: ApprovalStore):
    request = _make_request()
    created = store.create(request)
    assert created.request_id == request.request_id
    assert created.status == "pending"
    assert created.execution_state == "idle"
    assert created.args == request.args
    assert created.args_hash == args_hash(request.tool_name, request.args)
    assert created.recommendation == request.recommendation
    assert created.created_at == request.created_at
    assert created.created_at.tzinfo is not None
    fetched = store.get(request.request_id)
    assert fetched is not None
    assert fetched == created


def test_create_duplicate_request_raises_conflict(store: ApprovalStore):
    request = _make_request()
    store.create(request)
    with pytest.raises(ConflictError):
        store.create(request)


def test_create_rejects_args_hash_mismatch(store: ApprovalStore):
    with pytest.raises(ConflictError):
        store.create(_make_request(args_hash_value="not-the-real-hash"))


def test_get_missing_returns_none(store: ApprovalStore):
    assert store.get("REQ-not-exist") is None


def test_list_pending_orders_by_created_at(store: ApprovalStore):
    earlier = _make_request(created_at=BASE - timedelta(minutes=2))
    later = _make_request(created_at=BASE - timedelta(minutes=1))
    store.create(later)
    store.create(earlier)
    pending = store.list_pending()
    assert [item.request_id for item in pending] == [earlier.request_id, later.request_id]
    store.approve(earlier.request_id)
    assert [item.request_id for item in store.list_pending()] == [later.request_id]


# --------------------------------------------------------------------------- #
# 审批通过 / token 签发
# --------------------------------------------------------------------------- #


def test_approve_then_verify_token_passes(store: ApprovalStore):
    request = store.create(_make_request())
    approved = store.approve(request.request_id, approver="alice")
    assert approved.status == "approved"
    assert approved.approver == "alice"
    assert approved.idempotency_key == f"{request.trace_id}:{request.request_id}"
    assert approved.expires_at > datetime.now(timezone.utc)

    token, expires_at_iso = store.issue_token(request.request_id)
    assert isinstance(token, str) and len(token) == 64
    assert expires_at_iso == approved.expires_at.isoformat()
    assert (
        store.verify_and_check(
            request.request_id,
            request.tool_name,
            args_hash(request.tool_name, request.args),
            token,
        )
        is True
    )


def test_approve_twice_raises_conflict(store: ApprovalStore):
    request = store.create(_make_request())
    store.approve(request.request_id)
    with pytest.raises(ConflictError):
        store.approve(request.request_id, approver="bob")


def test_approve_missing_raises_not_found(store: ApprovalStore):
    with pytest.raises(NotFound):
        store.approve("REQ-not-exist")


def test_issue_token_requires_approved(store: ApprovalStore):
    request = store.create(_make_request())
    with pytest.raises(ConflictError):
        store.issue_token(request.request_id)


def test_issue_token_rejects_expired(store: ApprovalStore):
    request = store.create(_make_request())
    store.approve(request.request_id)
    _set_expires_at(request.request_id, _past_iso())
    with pytest.raises(InvalidToken):
        store.issue_token(request.request_id)


def test_verify_and_check_rejects_expired_token(store: ApprovalStore):
    request = store.create(_make_request())
    store.approve(request.request_id)
    token, _ = store.issue_token(request.request_id)
    _set_expires_at(request.request_id, _past_iso())
    with pytest.raises(InvalidToken):
        store.verify_and_check(request.request_id, request.tool_name, request.args_hash, token)


@pytest.mark.parametrize(
    ("tool_name", "hash_override"),
    [
        ("erp.adjust_schedule", None),  # 工具名与审批绑定不一致
        (None, "wrong-args-hash"),  # args_hash 不一致
    ],
)
def test_verify_and_check_rejects_binding_mismatch(store: ApprovalStore, tool_name, hash_override):
    request = store.create(_make_request())
    store.approve(request.request_id)
    token, _ = store.issue_token(request.request_id)
    with pytest.raises(InvalidToken):
        store.verify_and_check(
            request.request_id,
            tool_name or request.tool_name,
            hash_override or request.args_hash,
            token,
        )


def test_verify_and_check_rejects_bad_token_and_missing_request(store: ApprovalStore):
    request = store.create(_make_request())
    store.approve(request.request_id)
    valid, _ = store.issue_token(request.request_id)
    tampered = valid[:-1] + ("0" if valid[-1] != "0" else "1")
    with pytest.raises(InvalidToken):
        store.verify_and_check(request.request_id, request.tool_name, request.args_hash, tampered)
    with pytest.raises(InvalidToken):
        store.verify_and_check("REQ-not-exist", request.tool_name, request.args_hash, valid)


def test_verify_and_check_rejects_non_idle_execution(store: ApprovalStore):
    request = store.create(_make_request())
    store.approve(request.request_id)
    token, _ = store.issue_token(request.request_id)
    store.mark_in_progress(request.request_id, audit_id="A-1")
    with pytest.raises(ConflictError):
        store.verify_and_check(request.request_id, request.tool_name, request.args_hash, token)


# --------------------------------------------------------------------------- #
# 拒绝 / 取消 / 转人工
# --------------------------------------------------------------------------- #


def test_reject_pending(store: ApprovalStore):
    request = store.create(_make_request())
    rejected = store.reject(request.request_id, reason="参数不合理")
    assert rejected.status == "rejected"
    assert rejected.reason == "参数不合理"
    assert store.list_pending() == []
    with pytest.raises(ConflictError):
        store.approve(request.request_id)


def test_cancel_only_pending(store: ApprovalStore):
    request = store.create(_make_request())
    cancelled = store.cancel(request.request_id)
    assert cancelled.status == "cancelled"
    with pytest.raises(ConflictError):
        store.cancel(request.request_id)


def test_cancel_rejected_for_approved(store: ApprovalStore):
    request = store.create(_make_request())
    store.approve(request.request_id)
    with pytest.raises(ConflictError):
        store.cancel(request.request_id)


def test_escalate_pending_and_conflict_afterwards(store: ApprovalStore):
    request = store.create(_make_request())
    escalated = store.escalate(request.request_id, reason="需人工判断")
    assert escalated.status == "escalated"
    assert escalated.reason == "需人工判断"
    with pytest.raises(ConflictError):
        store.escalate(request.request_id)


# --------------------------------------------------------------------------- #
# 执行状态机（并发条件更新）
# --------------------------------------------------------------------------- #


def test_mark_in_progress_is_atomic(store: ApprovalStore):
    request = store.create(_make_request())
    store.approve(request.request_id)
    store.mark_in_progress(request.request_id, audit_id="A-1")
    assert store.get(request.request_id).execution_state == "in_progress"  # type: ignore[union-attr]
    with pytest.raises(ConflictError):
        store.mark_in_progress(request.request_id, audit_id="A-2")


def test_mark_in_progress_requires_approved(store: ApprovalStore):
    request = store.create(_make_request())
    with pytest.raises(ConflictError):
        store.mark_in_progress(request.request_id, audit_id="A-1")


def test_mark_used_once_then_conflict(store: ApprovalStore):
    request = store.create(_make_request())
    store.approve(request.request_id)
    store.mark_in_progress(request.request_id, audit_id="A-1")
    store.mark_used(request.request_id, audit_id="A-1")
    assert store.get(request.request_id).execution_state == "used"  # type: ignore[union-attr]
    with pytest.raises(ConflictError):
        store.mark_used(request.request_id, audit_id="A-2")


def test_mark_failed_then_retry_then_used(store: ApprovalStore):
    request = store.create(_make_request())
    store.approve(request.request_id)
    store.mark_in_progress(request.request_id, audit_id="A-1")
    store.mark_failed(request.request_id, audit_id="A-1")

    failed = store.get(request.request_id)
    assert failed is not None
    assert failed.execution_state == "failed"
    assert failed.status == "approved"
    with pytest.raises(ConflictError):
        store.mark_used(request.request_id, audit_id="A-1")

    retried = store.retry(request.request_id)
    assert retried.execution_state == "idle"
    assert retried.retry_count == 1
    token, _ = store.issue_token(request.request_id)
    assert store.verify_and_check(request.request_id, request.tool_name, request.args_hash, token) is True

    store.mark_in_progress(request.request_id, audit_id="A-2")
    store.mark_used(request.request_id, audit_id="A-2")
    assert store.get(request.request_id).execution_state == "used"  # type: ignore[union-attr]


def test_retry_requires_failed_state(store: ApprovalStore):
    request = store.create(_make_request())
    store.approve(request.request_id)
    with pytest.raises(ConflictError):
        store.retry(request.request_id)


def test_retry_respects_max_retries(store: ApprovalStore):
    max_retries = int(CONFIG["max_tool_retries"])
    request = store.create(_make_request())
    store.approve(request.request_id)
    store.mark_in_progress(request.request_id, audit_id="A-0")
    store.mark_failed(request.request_id, audit_id="A-0")

    for attempt in range(1, max_retries + 1):
        retried = store.retry(request.request_id)
        assert retried.retry_count == attempt
        token, _ = store.issue_token(request.request_id)
        assert store.verify_and_check(request.request_id, request.tool_name, request.args_hash, token) is True
        store.mark_in_progress(request.request_id, audit_id=f"A-{attempt}")
        store.mark_failed(request.request_id, audit_id=f"A-{attempt}")

    with pytest.raises(ConflictError):
        store.retry(request.request_id)


def test_retry_after_expiry_raises_invalid_token(store: ApprovalStore):
    request = store.create(_make_request())
    store.approve(request.request_id)
    store.mark_in_progress(request.request_id, audit_id="A-1")
    store.mark_failed(request.request_id, audit_id="A-1")
    _set_expires_at(request.request_id, _past_iso())
    with pytest.raises(InvalidToken):
        store.retry(request.request_id)


def test_non_retryable_failure_escalates(store: ApprovalStore):
    request = store.create(_make_request())
    store.approve(request.request_id)
    store.mark_in_progress(request.request_id, audit_id="A-1")
    store.mark_failed(request.request_id, audit_id="A-1", retryable=False)
    failed = store.get(request.request_id)
    assert failed is not None
    assert failed.status == "escalated"
    assert failed.execution_state == "failed"
    with pytest.raises(ConflictError):
        store.retry(request.request_id)


# --------------------------------------------------------------------------- #
# ApprovalRouter：三分支 + manual_review
# --------------------------------------------------------------------------- #


def _router(store: ApprovalStore) -> ApprovalRouter:
    return ApprovalRouter(store=store)


def test_router_read_only_auto_execute(store: ApprovalStore):
    decision = _router(store).route(
        _make_rec("check_wms_receiving", confidence=0.9),
        conflicts=[_make_conflict()],
        data_quality_warning=False,
        trace_id="T-001",
    )
    assert isinstance(decision, RoutingDecision)
    assert decision.kind == "not_required"
    assert decision.approval_request is None
    assert store.list_pending() == []


def test_router_read_only_low_confidence_escalates(store: ApprovalStore):
    decision = _router(store).route(
        _make_rec("check_wms_quality", confidence=CONFIG["confidence_auto_execute_threshold"] - 0.01),
        conflicts=[_make_conflict()],
        data_quality_warning=False,
        trace_id="T-001",
    )
    assert decision.kind == "escalated"
    assert decision.approval_request is None
    assert decision.reason == "read_only_low_confidence"


def test_router_read_only_data_quality_warning_escalates(store: ApprovalStore):
    decision = _router(store).route(
        _make_rec("check_wms_receiving", confidence=0.9),
        conflicts=[_make_conflict(data_quality_warning=True)],
        data_quality_warning=True,
        trace_id="T-001",
    )
    assert decision.kind == "escalated"
    assert decision.reason == "data_quality_warning"


def test_router_write_creates_pending_request(store: ApprovalStore):
    rec = _make_rec("cross_warehouse_transfer", confidence=0.82)
    conflict = _make_conflict()
    decision = _router(store).route(
        rec,
        conflicts=[conflict],
        data_quality_warning=False,
        trace_id="T-1001",
    )
    assert decision.kind == "pending"
    request = decision.approval_request
    assert request is not None
    assert request.trace_id == "T-1001"
    assert request.status == "pending"
    assert request.execution_state == "idle"
    assert request.tool_name == "wms.transfer_stock"
    assert request.args == rec.tool_args
    assert request.args_hash == args_hash("wms.transfer_stock", rec.tool_args)
    assert request.recommendation == rec
    assert request.evidence and request.evidence[0]["systems"] == ["ERP", "WMS"]
    assert request.evidence[0]["summary"] == conflict.description
    assert store.get(request.request_id) == request
    assert [item.request_id for item in store.list_pending()] == [request.request_id]


@pytest.mark.parametrize(
    ("confidence", "data_quality_warning", "expected_reason"),
    [
        (CONFIG["confidence_escalate_threshold"] - 0.01, False, "low_confidence"),
        (0.82, True, "data_quality_warning"),
    ],
)
def test_router_write_escalates(store: ApprovalStore, confidence, data_quality_warning, expected_reason):
    decision = _router(store).route(
        _make_rec("escalate_supplier", confidence=confidence),
        conflicts=[_make_conflict()],
        data_quality_warning=data_quality_warning,
        trace_id="T-001",
    )
    assert decision.kind == "escalated"
    assert decision.reason == expected_reason
    assert decision.approval_request is None
    assert store.list_pending() == []


def test_router_manual_review_flag(store: ApprovalStore):
    decision = _router(store).route(
        _make_rec("cross_warehouse_transfer", confidence=0.82),
        conflicts=[_make_conflict()],
        data_quality_warning=False,
        manual_review=True,
        trace_id="T-001",
    )
    assert decision.kind == "escalated"
    assert decision.reason == "manual_review"
    assert decision.approval_request is None
    assert store.list_pending() == []


def test_router_manual_review_action_type(store: ApprovalStore):
    rec = _make_rec(
        "manual_review",
        tool_args={},
        read_only=False,
        requires_approval=False,
    )
    decision = _router(store).route(
        rec,
        conflicts=[_make_conflict()],
        data_quality_warning=False,
        trace_id="T-001",
    )
    assert decision.kind == "escalated"
    assert decision.reason == "manual_review"


def test_router_escalates_unknown_action_type(store: ApprovalStore):
    rec = _make_rec(
        "llm_invented_action",
        tool_args={"material_id": "MAT-001"},
        tool_name="wms.transfer_stock",
        read_only=False,
        requires_approval=False,
    )
    decision = _router(store).route(
        rec,
        conflicts=[_make_conflict()],
        data_quality_warning=False,
        trace_id="T-001",
    )
    assert decision.kind == "escalated"
    assert decision.reason is not None and "unknown_action_type" in decision.reason
    assert store.list_pending() == []


def test_router_write_ignores_llm_requires_approval_flag(store: ApprovalStore):
    """写工具 requires_approval 以 9.4 白名单为准，LLM 传 False 也必须走审批。"""
    rec = _make_rec("cross_warehouse_transfer", confidence=0.82, requires_approval=False)
    decision = _router(store).route(
        rec,
        conflicts=[_make_conflict()],
        data_quality_warning=False,
        trace_id="T-001",
    )
    assert decision.kind == "pending"
    assert decision.approval_request is not None


def test_router_tool_name_mismatch_escalates(store: ApprovalStore):
    rec = _make_rec("cross_warehouse_transfer", confidence=0.82)
    mismatched = rec.model_copy(update={"tool_name": "erp.adjust_schedule"})
    decision = _router(store).route(
        mismatched,
        conflicts=[_make_conflict()],
        data_quality_warning=False,
        trace_id="T-001",
    )
    assert decision.kind == "escalated"
    assert decision.reason is not None and "tool_name_mismatch" in decision.reason
    assert store.list_pending() == []
