"""Tool Gateway 单测：执行顺序、审计、审批、超时、幂等与写后读一致性。

覆盖 task-1 / 说明书 §8.2 / §8.3 / §7.4 的验收点：
- schema 非法、无权限、写工具无审批均落审计（拒绝也留痕）；
- 审计顺序：先 `audit.start` 落库，失败路径不允许“只有成功记录”；
- 写工具返回 ok + 业务 ID + new_*，读工具能读到 MOCK_OVERRIDES 叠加后的新值；
- 写工具幂等（同 key 两次同结果、副作用只一次），不同审批的两次调拨 new_* 累加；
- 超时审计 status=timeout，写操作失败 mark_failed(retryable=True)。
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import timedelta
from typing import Any

import pytest

from app.adapters.base import clear_simulations, set_simulation
from app.config import CONFIG
from app.db import reset_db
from app.errors import (
    ApprovalRequired,
    ConflictError,
    InvalidToken,
    PermissionDenied,
    SchemaInvalid,
    ToolNotFound,
    WriteToolNotAllowed,
)
from app.gateway import mock_store
from app.gateway.audit import read_trace
from app.gateway.executor import ToolContext, execute_tool
from app.gateway.registry import TOOLS, get_tool, validate_registry
from app.models.tools import TOOL_SPECS
from app.utils.hashutils import args_hash
from app.utils.timeutils import iso, now_utc

ALL_PERMISSIONS = {
    "erp:read",
    "wms:read",
    "mes:read",
    "srm:read",
    "erp:write",
    "wms:write",
    "mes:write",
    "srm:write",
}

TRANSFER_ARGS: dict[str, Any] = {
    "from_warehouse": "WH-B",
    "to_warehouse": "WH-A",
    "material_id": "MAT-001",
    "qty": 40,
}


@pytest.fixture(autouse=True)
def _isolate_gateway():
    """隔离 SQLite 审计表与进程级 mock 状态，避免用例间串扰。"""
    reset_db()
    mock_store.reset_mock_store()
    clear_simulations()
    yield
    clear_simulations()


# --------------------------------------------------------------------------- #
# 审批存储替身（与 app.approval.store.ApprovalStore 的网关接口一致）
# --------------------------------------------------------------------------- #
class FakeApprovalStore:
    """最小审批存储替身：实现 executor 依赖的 4 个接口并记录调用。"""

    def __init__(self, *, allow: bool = True) -> None:
        self.allow = allow
        self.verify_calls: list[tuple[Any, str, str, Any]] = []
        self.in_progress: list[tuple[str, str]] = []
        self.used: list[tuple[str, str]] = []
        self.failed: list[tuple[str, str, bool]] = []

    def verify_and_check(self, request_id: Any, tool_name: str, args_hash_value: str, token: Any) -> bool:
        self.verify_calls.append((request_id, tool_name, args_hash_value, token))
        if not self.allow:
            return False
        return request_id is not None and token == "tok-ok"

    def mark_in_progress(self, request_id: str, audit_id: str) -> None:
        self.in_progress.append((request_id, audit_id))

    def mark_used(self, request_id: str, audit_id: str) -> None:
        self.used.append((request_id, audit_id))

    def mark_failed(self, request_id: str, audit_id: str, retryable: bool = True) -> None:
        self.failed.append((request_id, audit_id, retryable))


class RaisingApprovalStore(FakeApprovalStore):
    """校验时直接抛审批层异常的替身（token 失效 / 并发冲突）。"""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def verify_and_check(self, request_id: Any, tool_name: str, args_hash_value: str, token: Any) -> bool:
        raise self.error


class ConflictOnProgressStore(FakeApprovalStore):
    """mark_in_progress 时抛并发冲突的替身。"""

    def mark_in_progress(self, request_id: str, audit_id: str) -> None:
        raise ConflictError("审批执行状态冲突（并发或已过期）")


# --------------------------------------------------------------------------- #
# 辅助
# --------------------------------------------------------------------------- #
def make_ctx(
    trace_id: str = "T-TEST-0001",
    *,
    permissions: set[str] | None = None,
    store: FakeApprovalStore | None = None,
    request_id: str | None = None,
    token: str | None = None,
    timeout: float | None = None,
) -> ToolContext:
    """构造工具上下文：默认拥有全部读写权限。"""
    return ToolContext(
        trace_id=trace_id,
        permissions=set(ALL_PERMISSIONS if permissions is None else permissions),
        approval_store=store,
        approval_request_id=request_id,
        approval_token=token,
        tool_timeout_override=timeout,
    )


def approved_ctx(
    trace_id: str = "T-TEST-0001", *, allow: bool = True
) -> tuple[ToolContext, FakeApprovalStore]:
    """构造已通过审批的写操作上下文。"""
    store = FakeApprovalStore(allow=allow)
    ctx = make_ctx(trace_id, store=store, request_id="AP-0001", token="tok-ok")
    return ctx, store


def audit_rows(trace_id: str) -> list[dict[str, Any]]:
    """读取某 trace 的全部审计行。"""
    return read_trace(trace_id)["audit_log"]


def single_audit_row(trace_id: str) -> dict[str, Any]:
    """断言该 trace 只有一条审计（一次调用一条终态记录），并返回它。"""
    rows = audit_rows(trace_id)
    assert len(rows) == 1, rows
    return rows[0]


# --------------------------------------------------------------------------- #
# 注册表
# --------------------------------------------------------------------------- #
def test_registry_matches_tool_specs():
    validate_registry()
    assert set(TOOLS) == set(TOOL_SPECS)
    assert len(TOOLS) == 10
    for name, (spec, fn) in TOOLS.items():
        assert spec is TOOL_SPECS[name]
        assert callable(fn)
    with pytest.raises(ToolNotFound):
        get_tool("no.such.tool")


# --------------------------------------------------------------------------- #
# 读工具
# --------------------------------------------------------------------------- #
async def test_read_tool_success_fields_and_audit():
    ctx = make_ctx("T-READ-001")
    result = await execute_tool("erp.get_kit_status", {"material_id": "MAT-001"}, ctx)

    assert result["material_id"] == "MAT-001"
    assert result["system"] == "ERP"
    assert result["source_status"] == "fresh"
    assert result["kit_ready"] is True
    assert result["available_qty"] == 120
    assert result["as_of"].endswith("+00:00")

    row = single_audit_row("T-READ-001")
    assert row["result_status"] == "success"
    assert row["tool"] == "erp.get_kit_status"
    assert row["caller"] == "agent"
    assert uuid.UUID(row["id"]).version == 4
    assert row["latency_ms"] is not None
    assert row["result_json"] == result


@pytest.mark.parametrize("tool_name", [name for name, spec in TOOL_SPECS.items() if spec.read_only])
async def test_all_read_tools_pass_output_schema(tool_name: str):
    """6 个读工具的 output_schema 必填字段均被满足（executor 会做输出校验）。"""
    ctx = make_ctx(f"T-READ-{tool_name}")
    result = await execute_tool(tool_name, {"material_id": "MAT-001"}, ctx)
    required = TOOL_SPECS[tool_name].output_schema.get("required", [])
    assert set(required) <= set(result)
    for field in ("material_id", "system", "as_of", "source_status"):
        assert field in result
    assert single_audit_row(f"T-READ-{tool_name}")["result_status"] == "success"


async def test_missing_system_degrades_without_business_fields():
    """MISSING 降级：只返回基础字段，不伪造业务值，也不让 executor 抛 schema 错。"""
    result = await execute_tool("srm.get_lead_time", {"material_id": "MAT-999"}, make_ctx("T-MISS-001"))
    assert result["material_id"] == "MAT-999"
    assert result["source_status"] == "missing"
    assert "lead_time_delayed" not in result
    assert single_audit_row("T-MISS-001")["result_status"] == "success"


# --------------------------------------------------------------------------- #
# 拒绝路径：schema / 权限 / 工具不存在
# --------------------------------------------------------------------------- #
async def test_schema_invalid_is_audited():
    with pytest.raises(SchemaInvalid):
        await execute_tool("erp.get_kit_status", {}, make_ctx("T-SCHEMA-001"))
    row = single_audit_row("T-SCHEMA-001")
    assert row["result_status"] == "schema_invalid"
    assert row["error"]
    assert row["result_json"] is None


async def test_permission_denied_is_audited():
    ctx = make_ctx("T-PERM-001", permissions={"wms:read"})
    with pytest.raises(PermissionDenied):
        await execute_tool("erp.get_kit_status", {"material_id": "MAT-001"}, ctx)
    assert single_audit_row("T-PERM-001")["result_status"] == "permission_denied"


async def test_tool_not_found_is_audited():
    with pytest.raises(ToolNotFound):
        await execute_tool("no.such.tool", {}, make_ctx("T-NF-001"))
    assert single_audit_row("T-NF-001")["result_status"] == "tool_not_found"


# --------------------------------------------------------------------------- #
# 写工具审批闸门
# --------------------------------------------------------------------------- #
async def test_write_without_approval_store_raises_approval_required():
    ctx = make_ctx("T-APP-001")
    with pytest.raises(ApprovalRequired):
        await execute_tool("wms.transfer_stock", TRANSFER_ARGS, ctx)
    assert single_audit_row("T-APP-001")["result_status"] == "approval_required"
    assert mock_store.MOCK_OVERRIDES == {}


async def test_write_with_rejected_approval_raises_approval_required():
    ctx, store = approved_ctx("T-APP-002", allow=False)
    with pytest.raises(ApprovalRequired):
        await execute_tool("wms.transfer_stock", TRANSFER_ARGS, ctx)
    assert single_audit_row("T-APP-002")["result_status"] == "approval_required"
    assert store.verify_calls  # 已尝试校验审批
    assert store.in_progress == []
    assert mock_store.MOCK_OVERRIDES == {}


async def test_approval_binds_tool_and_args_hash():
    ctx, store = approved_ctx("T-HASH-001")
    await execute_tool("wms.transfer_stock", TRANSFER_ARGS, ctx)
    assert store.verify_calls[0] == (
        "AP-0001",
        "wms.transfer_stock",
        args_hash("wms.transfer_stock", TRANSFER_ARGS),
        "tok-ok",
    )
    # has_approval 与 validate_approval 同源，均走 verify_and_check
    assert ctx.has_approval("wms.transfer_stock", TRANSFER_ARGS) is True
    assert ctx.validate_approval("wms.transfer_stock", TRANSFER_ARGS) is True
    assert len(store.verify_calls) == 3


async def test_approval_token_error_is_denied_with_specific_status():
    ctx = make_ctx(
        "T-INV-001",
        store=RaisingApprovalStore(InvalidToken("审批 token 无效或已过期")),
        request_id="AP-0001",
        token="bad-token",
    )
    with pytest.raises(InvalidToken):
        await execute_tool("wms.transfer_stock", TRANSFER_ARGS, ctx)
    assert single_audit_row("T-INV-001")["result_status"] == "invalid_token"


async def test_concurrent_mark_in_progress_conflict_is_denied():
    ctx = make_ctx(
        "T-CONFLICT-001",
        store=ConflictOnProgressStore(),
        request_id="AP-0001",
        token="tok-ok",
    )
    with pytest.raises(ConflictError):
        await execute_tool("wms.transfer_stock", TRANSFER_ARGS, ctx)
    assert single_audit_row("T-CONFLICT-001")["result_status"] == "conflict"
    assert mock_store.MOCK_OVERRIDES == {}


async def test_write_tool_not_in_whitelist_is_denied_before_approval(monkeypatch):
    monkeypatch.setitem(CONFIG, "allowed_write_tools", [])
    ctx, store = approved_ctx("T-WL-001", allow=False)
    with pytest.raises(WriteToolNotAllowed):
        await execute_tool("wms.transfer_stock", TRANSFER_ARGS, ctx)
    assert single_audit_row("T-WL-001")["result_status"] == "write_tool_not_allowed"
    assert store.verify_calls == []  # 白名单先于审批校验


# --------------------------------------------------------------------------- #
# 写工具成功路径：new_* + overrides 读回 + mark_in_progress/used
# --------------------------------------------------------------------------- #
async def test_transfer_success_new_fields_and_read_after_write():
    ctx, store = approved_ctx("T-TRANS-001")
    result = await execute_tool("wms.transfer_stock", TRANSFER_ARGS, ctx)

    assert result["ok"] is True
    assert result["transfer_id"] == "TR-3001"
    assert result["new_physical_available"] == 40
    assert result["new_other_warehouse_qty"] == 0
    assert result["trace_id"] == "T-TRANS-001"

    row = single_audit_row("T-TRANS-001")
    assert row["result_status"] == "success"
    assert store.in_progress == [("AP-0001", row["id"])]
    assert store.used == [("AP-0001", row["id"])]
    assert store.failed == []

    stock = await execute_tool("wms.get_physical_stock", {"material_id": "MAT-001"}, make_ctx("T-TRANS-001"))
    assert stock["physical_available"] == 40
    assert stock["other_warehouse_qty"] == 0
    assert stock["receiving_pending"] == 40


async def test_write_is_idempotent_for_same_key():
    ctx, _store = approved_ctx("T-IDEM-001")
    first = await execute_tool("wms.transfer_stock", TRANSFER_ARGS, ctx)
    second = await execute_tool("wms.transfer_stock", TRANSFER_ARGS, ctx)

    assert second == first
    # 副作用只发生一次：physical 40（而非 80），且只消耗一个 TR ID
    assert mock_store.get_overrides("MAT-001", "WMS")["physical_available"] == 40
    assert mock_store.get_overrides("MAT-001", "WMS")["other_warehouse_qty"] == 0
    assert mock_store.next_id("TR") == "TR-3002"

    stock = await execute_tool("wms.get_physical_stock", {"material_id": "MAT-001"}, make_ctx("T-IDEM-001"))
    assert stock["physical_available"] == 40


async def test_new_fields_accumulate_across_separate_writes():
    """两次独立审批的调拨：new_* 必须基于 overrides 累加，而不是回到 mock 初值。"""
    first_ctx, _ = approved_ctx("T-ACC-001")
    first = await execute_tool("wms.transfer_stock", {**TRANSFER_ARGS, "qty": 20}, first_ctx)
    assert first["new_physical_available"] == 20
    assert first["new_other_warehouse_qty"] == 20

    second_ctx = make_ctx("T-ACC-002", store=FakeApprovalStore(), request_id="AP-0002", token="tok-ok")
    second = await execute_tool("wms.transfer_stock", {**TRANSFER_ARGS, "qty": 20}, second_ctx)
    assert second["transfer_id"] == "TR-3002"
    assert second["new_physical_available"] == 40
    assert second["new_other_warehouse_qty"] == 0


async def test_expedite_order_updates_mes_and_read_after_write():
    ctx, _ = approved_ctx("T-MES-001")
    new_time = iso(now_utc() + timedelta(days=1))
    result = await execute_tool(
        "mes.expedite_order",
        {"material_id": "MAT-001", "work_order_id": "WO-5001", "new_expected_completion": new_time},
        ctx,
    )
    assert result["ok"] is True
    assert result["work_order_id"] == "WO-5001"
    assert result["new_expected_completion"] == new_time

    wip = await execute_tool("mes.get_wip_status", {"material_id": "MAT-001"}, make_ctx("T-MES-002"))
    assert wip["expected_completion"] == new_time
    assert wip["work_order_id"] == "WO-5001"


async def test_send_escalation_updates_srm_and_read_after_write():
    ctx, _ = approved_ctx("T-SRM-001")
    target = iso(now_utc() + timedelta(days=1))
    result = await execute_tool(
        "srm.send_escalation",
        {"po_id": "PO-2001", "supplier_id": "SUP-001", "material_id": "MAT-001", "target_date": target},
        ctx,
    )
    assert result["ok"] is True
    assert result["escalation_id"] == "ESC-4001"
    assert result["new_promised_date"] == target

    srm = await execute_tool("srm.get_lead_time", {"material_id": "MAT-001"}, make_ctx("T-SRM-002"))
    assert srm["promised_date"] == target
    assert srm["supplier_confirm_status"] == "pending"


async def test_adjust_schedule_records_order_override():
    ctx, _ = approved_ctx("T-ERP-001")
    new_date = iso(now_utc() + timedelta(days=6))
    result = await execute_tool(
        "erp.adjust_schedule",
        {"order_id": "SO-1001", "material_id": "MAT-001", "new_schedule_date": new_date},
        ctx,
    )
    assert result["ok"] is True
    assert result["schedule_id"] == "SCH-6001"
    assert result["new_schedule_date"] == new_date
    assert mock_store.get_order_override("SO-1001") == new_date


# --------------------------------------------------------------------------- #
# 写工具 mismatch / 执行失败
# --------------------------------------------------------------------------- #
async def test_transfer_over_other_quantity_fails_and_marks_failed():
    ctx, store = approved_ctx("T-FAIL-001")
    with pytest.raises(ConflictError):
        await execute_tool("wms.transfer_stock", {**TRANSFER_ARGS, "qty": 100}, ctx)
    row = single_audit_row("T-FAIL-001")
    assert row["result_status"] == "fail"
    assert store.in_progress == [("AP-0001", row["id"])]
    assert store.failed == [("AP-0001", row["id"], True)]
    assert store.used == []
    assert mock_store.MOCK_OVERRIDES == {}


async def test_transfer_unknown_source_warehouse_fails():
    ctx, _ = approved_ctx("T-FAIL-002")
    bad_args = {**TRANSFER_ARGS, "from_warehouse": "WH-Z"}
    with pytest.raises(ConflictError):
        await execute_tool("wms.transfer_stock", bad_args, ctx)
    assert single_audit_row("T-FAIL-002")["result_status"] == "fail"


async def test_adjust_schedule_unknown_order_fails():
    ctx, _ = approved_ctx("T-FAIL-003")
    with pytest.raises(ConflictError):
        await execute_tool(
            "erp.adjust_schedule",
            {"order_id": "SO-9999", "material_id": "MAT-001", "new_schedule_date": iso(now_utc())},
            ctx,
        )
    assert single_audit_row("T-FAIL-003")["result_status"] == "fail"


# --------------------------------------------------------------------------- #
# 超时
# --------------------------------------------------------------------------- #
async def test_read_timeout_is_audited():
    set_simulation("WMS", "timeout", delay_sec=5)
    ctx = make_ctx("T-TO-001", timeout=0.05)
    with pytest.raises(asyncio.TimeoutError):
        await execute_tool("wms.get_physical_stock", {"material_id": "MAT-001"}, ctx)
    row = single_audit_row("T-TO-001")
    assert row["result_status"] == "timeout"
    assert row["latency_ms"] is not None


async def test_write_timeout_marks_failed_retryable():
    set_simulation("WMS", "timeout", delay_sec=5)
    ctx, store = approved_ctx("T-TO-002")
    ctx.tool_timeout_override = 0.05
    with pytest.raises(asyncio.TimeoutError):
        await execute_tool("wms.transfer_stock", TRANSFER_ARGS, ctx)
    row = single_audit_row("T-TO-002")
    assert row["result_status"] == "timeout"
    assert store.in_progress == [("AP-0001", row["id"])]
    assert store.failed == [("AP-0001", row["id"], True)]
    assert store.used == []


# --------------------------------------------------------------------------- #
# 输出 schema 校验（执行期失败）
# --------------------------------------------------------------------------- #
async def test_output_schema_violation_is_audited_as_fail(monkeypatch):
    spec = TOOL_SPECS["erp.get_kit_status"]

    async def bad_fn(args: dict[str, Any], ctx: Any, idempotency_key: str) -> dict[str, Any]:
        return {"material_id": "MAT-001", "kit_ready": "not-a-boolean"}

    monkeypatch.setitem(TOOLS, "erp.get_kit_status", (spec, bad_fn))
    with pytest.raises(SchemaInvalid):
        await execute_tool("erp.get_kit_status", {"material_id": "MAT-001"}, make_ctx("T-OUT-001"))
    row = single_audit_row("T-OUT-001")
    assert row["result_status"] == "fail"
    assert "输出 schema" in (row["error"] or "")
