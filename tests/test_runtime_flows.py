"""运行时编排验收测试（说明书 §6.4 / §9.1 / §10.2 / §12.2 / §12.4 / §14）。

覆盖 task-4 要求的状态机全链路（真实 LangGraph + SQLite checkpoint + 审批 store，LLM 用离线 mock）：
- diagnose → select → approve → completed（不重跑 observe、args_hash 三处一致、verify_result）；
- reject → rejected；escalate → escalated；cancel → waiting_selection 且 selected_rec 清空；
- failed → retry → completed（失败 token 不消费、重试后 used）；
- resume 锁：同 trace 并发恢复只允许一个；
- manual_review：关键系统缺失时直接 escalated，不产生写审批。
"""

from __future__ import annotations

from typing import Any

import pytest

from app.adapters.base import clear_simulations, set_simulation
from app.agent import runtime
from app.approval.store import ApprovalStore
from app.config import CONFIG
from app.db import connect, reset_db
from app.errors import ConflictError
from app.gateway import mock_store
from app.models.domain import CONFLICT_TYPES, Recommendation
from app.utils.hashutils import args_hash

MATERIAL = "MAT-001"
DEFAULT_CONFIG = {
    "llm_enabled": True,
    "llm_provider": "mock",
    "llm_fallback_to_rules": True,
    "write_tools_require_approval": True,
    "mock_dynamic_as_of": True,
    "data_ttl_sec": 300,
    "confidence_auto_execute_threshold": 0.8,
    "confidence_escalate_threshold": 0.5,
    "llm_confidence_max": 0.95,
    "case_memory_enabled": True,
}


# --------------------------------------------------------------------------- #
# 夹具与辅助
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch):
    """每个用例隔离 DB / 进程级 mock 状态 / 故障注入 / 全局配置。"""
    reset_db()
    mock_store.reset_mock_store()
    clear_simulations()
    for key, value in DEFAULT_CONFIG.items():
        monkeypatch.setitem(CONFIG, key, value)
    runtime.bootstrap()
    yield
    clear_simulations()
    mock_store.reset_mock_store()
    reset_db()


def make_store() -> ApprovalStore:
    return ApprovalStore(secret_key=CONFIG["SECRET_KEY"])


def audit_rows(trace_id: str) -> list[dict[str, Any]]:
    with connect() as conn:
        return [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM audit_log WHERE trace_id=? ORDER BY timestamp, rowid", (trace_id,)
            ).fetchall()
        ]


def case_memory_count() -> int:
    with connect() as conn:
        return int(conn.execute("SELECT COUNT(*) AS c FROM case_memory").fetchone()["c"])


def find_recommendation(state: dict, rec_id: str) -> Recommendation:
    for rec in list(state.get("recommendations") or []) + list(state.get("auxiliary_recommendations") or []):
        if rec.rec_id == rec_id:
            return rec
    raise AssertionError(f"建议不存在: {rec_id}")


async def diagnose(material_id: str = MATERIAL) -> dict:
    state = await runtime.create_run(material_id)
    return await runtime.run_diagnose(state["trace_id"])


async def diagnose_select_approve_ready() -> tuple[dict, str]:
    """诊断 + select R-001，返回 (已进入 waiting_approval 的 state, request_id)。"""
    state = await diagnose()
    trace_id = state["trace_id"]
    state = await runtime.select_recommendation(trace_id, "R-001")
    return state, state["approval_request_id"]


# --------------------------------------------------------------------------- #
# diagnose：事实层 + LLM 归因 + 分层建议（§9.2 / §17.3）
# --------------------------------------------------------------------------- #


async def test_diagnose_produces_layered_llm_recommendations():
    state = await diagnose()
    trace_id = state["trace_id"]

    assert state["status"] == "waiting_selection"
    assert state["llm_mode"] == "llm"
    assert state["material_id"] == MATERIAL

    conflict_types = {conflict.conflict_type for conflict in state["conflicts"]}
    assert {"planned_vs_physical", "wip_not_ready", "supplier_delay_unreflected"} <= conflict_types
    assert conflict_types <= set(CONFLICT_TYPES)
    # LLM 归因只做假设：severity 仍为规则默认值。
    by_type = {conflict.conflict_type: conflict for conflict in state["conflicts"]}
    assert by_type["planned_vs_physical"].severity.value == "high"
    assert by_type["wip_not_ready"].severity.value == "medium"
    assert by_type["supplier_delay_unreflected"].severity.value == "medium"
    assert by_type["reservation_mismatch"].severity.value == "medium"

    conflict_ids = {conflict.conflict_id for conflict in state["conflicts"]}
    hypotheses = state["conflict_hypotheses"]
    assert len(hypotheses) >= 1
    for hypothesis in hypotheses:
        assert hypothesis.conflict_id in conflict_ids
        assert 0.0 <= hypothesis.confidence <= 1.0
        assert hypothesis.source in {"llm", "rule"}

    recommendations = state["recommendations"]
    auxiliary = state["auxiliary_recommendations"]
    assert len(recommendations) >= 2
    assert recommendations[0].rec_id == "R-001"
    for rec in recommendations:
        assert rec.read_only is False
        assert rec.requires_approval is True
        assert rec.tool_name is not None
        assert rec.tool_args
        assert rec.evidence_refs and set(rec.evidence_refs) <= conflict_ids
        assert rec.reasoning
        assert rec.expected_effect
        assert 0.0 <= rec.confidence <= float(CONFIG["llm_confidence_max"])
    for rec in auxiliary:
        assert rec.read_only is True
        assert rec.requires_approval is False
        assert rec.tool_name is not None
        assert rec.tool_args

    assert len(state["observation_plan"]) == 4
    assert [step["node"] for step in state["trace"]] == [
        "observe",
        "detect_conflict",
        "cross_validate",
        "recommend",
    ]


# --------------------------------------------------------------------------- #
# select → approve → completed（§9.1 / §10.2 / §17.4-5）
# --------------------------------------------------------------------------- #


async def test_select_creates_pending_approval_with_consistent_args_hash():
    state = await diagnose()
    trace_id = state["trace_id"]
    selected = state["recommendations"][0]

    state = await runtime.select_recommendation(trace_id, selected.rec_id)
    assert state["status"] == "waiting_approval"
    assert state["approval_status"] == "pending"
    assert state["selected_rec"] == selected.rec_id
    request_id = state["approval_request_id"]
    assert request_id

    request = make_store().get(request_id)
    assert request is not None
    assert request.trace_id == trace_id
    assert request.status == "pending"
    assert request.execution_state == "idle"
    assert request.tool_name == selected.tool_name
    assert request.args == selected.tool_args
    # §6.5：Recommendation.tool_args 与 ApprovalRequest.args 的 args_hash 完全一致。
    assert request.args_hash == args_hash(selected.tool_name, selected.tool_args)
    assert request.args_hash == args_hash(request.tool_name, request.args)
    assert request.recommendation.rec_id == selected.rec_id
    assert request.evidence and request.evidence[0]["conflict_id"]
    assert [item.request_id for item in make_store().list_pending()] == [request_id]


async def test_approve_resumes_to_completed_without_rerunning_observe():
    state = await diagnose()
    trace_id = state["trace_id"]
    state = await runtime.select_recommendation(trace_id, "R-001")
    request_id = state["approval_request_id"]
    store = make_store()
    store.approve(request_id, approver="tester")

    rows_before = audit_rows(trace_id)
    nodes_before = [step["node"] for step in state["trace"]]

    state = await runtime.resume_after_decision(trace_id, request_id, "approved")

    assert state["status"] == "completed"
    assert state["approval_status"] == "approved"
    assert state["error"] is None
    # 审批恢复不重跑 observe：trace 只追加 execute_write/verify/reflect，没有 observe。
    nodes_after = [step["node"] for step in state["trace"]]
    assert nodes_before == ["observe", "detect_conflict", "cross_validate", "recommend", "route_approval"]
    assert nodes_after[len(nodes_before):] == ["execute_write", "verify", "reflect"]
    assert "observe" not in nodes_after[len(nodes_before):]

    # 恢复期间只调用了 1 个写工具，没有新增只读工具调用。
    new_rows = audit_rows(trace_id)[len(rows_before):]
    assert [row["tool"] for row in new_rows] == ["wms.transfer_stock"]
    assert new_rows[0]["result_status"] == "success"

    result = state["final_action_result"]
    assert result is not None
    assert result["ok"] is True
    assert result["transfer_id"].startswith("TR-")
    assert result["new_physical_available"] == 40
    assert result["new_other_warehouse_qty"] == 0

    verify_result = state["verify_result"]
    assert verify_result is not None
    assert set(verify_result) >= {"WMS", "ERP", "MES", "SRM", "note"}
    assert verify_result["WMS"]["before"] == 0.0
    assert verify_result["WMS"]["after_mock"] == 40
    assert "未回写" in verify_result["note"]

    request = store.get(request_id)
    assert request is not None
    assert request.status == "approved"
    assert request.execution_state == "used"
    assert state["summary"]
    assert state["case_memory_refs"]
    assert case_memory_count() == 1


# --------------------------------------------------------------------------- #
# reject / escalate（§9.1 / §9.6 / §12.2）
# --------------------------------------------------------------------------- #


async def test_reject_resumes_to_rejected_and_writes_case_memory():
    state = await diagnose()
    trace_id = state["trace_id"]
    state = await runtime.select_recommendation(trace_id, "R-001")
    request_id = state["approval_request_id"]
    store = make_store()
    store.reject(request_id, reason="参数不合理")

    rows_before = audit_rows(trace_id)
    state = await runtime.resume_after_decision(trace_id, request_id, "rejected", reason="参数不合理")

    assert state["status"] == "rejected"
    assert state["approval_status"] == "rejected"
    assert state["selected_rec"] == "R-001"
    assert state["final_action_result"] is None
    assert state["summary"]
    assert state["case_memory_refs"]
    assert case_memory_count() == 1
    assert store.get(request_id).status == "rejected"  # type: ignore[union-attr]
    assert [row["tool"] for row in audit_rows(trace_id)[len(rows_before):]] == []
    assert [step["node"] for step in state["trace"]][-1] == "reflect"


async def test_escalate_resumes_to_escalated_without_executing_tool():
    state = await diagnose()
    trace_id = state["trace_id"]
    state = await runtime.select_recommendation(trace_id, "R-001")
    request_id = state["approval_request_id"]
    store = make_store()
    store.escalate(request_id, reason="需人工判断")

    rows_before = audit_rows(trace_id)
    state = await runtime.resume_after_decision(trace_id, request_id, "escalated", reason="需人工判断")

    assert state["status"] == "escalated"
    assert state["approval_status"] == "escalated"
    assert state["escalation_reason"] == "需人工判断"
    assert state["final_action_result"] is None
    assert state["case_memory_refs"]
    assert store.get(request_id).status == "escalated"  # type: ignore[union-attr]
    assert [row["tool"] for row in audit_rows(trace_id)[len(rows_before):]] == []
    assert [step["node"] for step in state["trace"]][-1] == "reflect"


# --------------------------------------------------------------------------- #
# cancel（§12.4：回退 waiting_selection、清空 selected_rec、旧审批 cancelled）
# --------------------------------------------------------------------------- #


async def test_cancel_restores_waiting_selection_and_clears_selected_rec():
    state = await diagnose()
    trace_id = state["trace_id"]
    state = await runtime.select_recommendation(trace_id, "R-001")
    request_id = state["approval_request_id"]
    store = make_store()
    store.cancel(request_id)

    state = runtime.cancel_selection(trace_id)
    assert state["status"] == "waiting_selection"
    assert state["selected_rec"] is None
    assert state["approval_request_id"] is None
    assert state["approval_status"] == "cancelled"
    assert store.get(request_id).status == "cancelled"  # type: ignore[union-attr]
    assert store.list_pending() == []

    # cancel 后可以重新 select 其他建议，并生成新的 pending 审批。
    state = await runtime.select_recommendation(trace_id, "R-002")
    assert state["status"] == "waiting_approval"
    assert state["selected_rec"] == "R-002"
    new_request_id = state["approval_request_id"]
    assert new_request_id and new_request_id != request_id
    pending = store.list_pending()
    assert [item.request_id for item in pending] == [new_request_id]

    # 已在 waiting_approval 时再次 select 必须 409（ConflictError）。
    with pytest.raises(ConflictError):
        await runtime.select_recommendation(trace_id, "R-003")


# --------------------------------------------------------------------------- #
# failed → retry → completed（§10.2：失败 token 不消费、retry 后 used）
# --------------------------------------------------------------------------- #


async def test_failed_execution_then_retry_completes_and_consumes_token_once():
    state = await diagnose()
    trace_id = state["trace_id"]
    state = await runtime.select_recommendation(trace_id, "R-001")
    request_id = state["approval_request_id"]
    store = make_store()
    store.approve(request_id, approver="tester")

    # 注入 WMS 故障，导致写工具执行失败。
    set_simulation("WMS", "error")
    state = await runtime.resume_after_decision(trace_id, request_id, "approved")

    assert state["status"] == "failed"
    assert state["approval_status"] == "approved"
    assert state["error"] and "执行失败" in state["error"]
    assert state["final_action_result"] is None
    failed_request = store.get(request_id)
    assert failed_request is not None
    assert failed_request.status == "approved"  # retryable，未转人工
    assert failed_request.execution_state == "failed"
    assert failed_request.retry_count == 0
    # 失败路径也要审计（先 start 后 fail）。
    tool_rows = [row for row in audit_rows(trace_id) if row["tool"] == "wms.transfer_stock"]
    assert [row["result_status"] for row in tool_rows] == ["fail"]

    clear_simulations()
    state = await runtime.retry_execution(request_id)

    assert state["status"] == "completed"
    assert state["approval_status"] == "approved"
    result = state["final_action_result"]
    assert result is not None and result["ok"] is True
    retried_request = store.get(request_id)
    assert retried_request is not None
    assert retried_request.status == "approved"
    assert retried_request.execution_state == "used"
    assert retried_request.retry_count == 1
    tool_rows = [row for row in audit_rows(trace_id) if row["tool"] == "wms.transfer_stock"]
    assert [row["result_status"] for row in tool_rows] == ["fail", "success"]
    assert [step["node"] for step in state["trace"]].count("execute_write") == 2


# --------------------------------------------------------------------------- #
# resume 锁（§6.4：同一 trace 同时只允许一个恢复流程）
# --------------------------------------------------------------------------- #


async def test_resume_lock_is_exclusive_and_released_after_resume():
    state = await diagnose()
    trace_id = state["trace_id"]
    state = await runtime.select_recommendation(trace_id, "R-001")
    request_id = state["approval_request_id"]
    make_store().approve(request_id, approver="tester")

    assert runtime.acquire_resume_lock(trace_id) is True
    assert runtime.acquire_resume_lock(trace_id) is False

    # 持有锁时并发恢复必须被拒绝，且不会执行写操作。
    with pytest.raises(ConflictError):
        await runtime.resume_after_decision(trace_id, request_id, "approved")
    assert [row["tool"] for row in audit_rows(trace_id)] == [
        "erp.get_kit_status",
        "wms.get_physical_stock",
        "mes.get_wip_status",
        "srm.get_lead_time",
    ]
    assert runtime.get_state(trace_id)["status"] == "waiting_approval"

    runtime.release_resume_lock(trace_id)
    assert runtime.acquire_resume_lock(trace_id) is True
    runtime.release_resume_lock(trace_id)

    # 正常恢复完成后锁必须被释放。
    state = await runtime.resume_after_decision(trace_id, request_id, "approved")
    assert state["status"] == "completed"
    assert runtime.acquire_resume_lock(trace_id) is True
    runtime.release_resume_lock(trace_id)


# --------------------------------------------------------------------------- #
# 只读辅助建议：select 后直接执行（not_required），不创建审批（§14「只读」）
# --------------------------------------------------------------------------- #


async def test_readonly_auxiliary_recommendation_executes_without_approval():
    state = await diagnose()
    trace_id = state["trace_id"]
    auxiliary = state["auxiliary_recommendations"]
    assert auxiliary and auxiliary[0].read_only is True
    rec_id = auxiliary[0].rec_id
    rows_before = audit_rows(trace_id)

    state = await runtime.select_recommendation(trace_id, rec_id)

    assert state["status"] == "completed"
    assert state["approval_status"] == "not_required"
    assert state["route_kind"] == "not_required"
    assert make_store().list_pending() == []
    result = state["final_action_result"]
    assert result is not None
    assert result["material_id"] == MATERIAL
    assert result["system"] == "WMS"
    assert result["receiving_pending"] == 40
    assert state["verify_result"]["read_only"] is True
    assert "只读核查" in state["verify_result"]["note"]
    assert [step["node"] for step in state["trace"]][-3:] == ["execute_tool", "verify", "reflect"]
    new_rows = audit_rows(trace_id)[len(rows_before):]
    assert [row["tool"] for row in new_rows] == ["wms.get_receiving_status"]
    assert [row["result_status"] for row in new_rows] == ["success"]



# --------------------------------------------------------------------------- #
# manual_review：关键系统 MISSING 且无冲突 → 直接 escalated，不产生写审批
# --------------------------------------------------------------------------- #


async def test_manual_review_when_critical_systems_missing():
    state = await diagnose("MAT-999")
    trace_id = state["trace_id"]

    assert state["status"] == "escalated"
    assert state["manual_review"] is True
    assert state["manual_review_reason"]
    assert "ERP" in state["manual_review_reason"]
    assert state["conflicts"] == []
    assert state["recommendations"] == []
    assert state["auxiliary_recommendations"] == []
    assert make_store().list_pending() == []
    assert [step["node"] for step in state["trace"]] == [
        "observe",
        "detect_conflict",
        "cross_validate",
        "reflect",
    ]
    # manual_review 不允许任何写工具调用。
    assert not [row for row in audit_rows(trace_id) if row["tool"] in CONFIG["allowed_write_tools"]]
