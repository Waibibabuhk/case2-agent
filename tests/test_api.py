"""HTTP API 验收测试（说明书 §12.3 路由表 / §12.4 select 与 cancel / §14 集成与安全项）。

全部走真实 FastAPI app（`httpx.ASGITransport`，不监听端口），隔离 DB 与进程级 mock 状态；
LLM 默认使用离线 mock，NLU 双意图用假客户端验证路由分支（真实 parse_task 逻辑仍执行）。
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import httpx
import pytest

from app.adapters.base import clear_simulations, set_simulation
from app.agent import runtime
from app.agent.llm_client import LLMClient
from app.api import routes_agent
from app.config import CONFIG
from app.db import connect, reset_db
from app.gateway import mock_store
from app.main import app as fastapi_app
from app.models.domain import TaskIntent

MATERIAL = "MAT-001"
DEFAULT_CONFIG = {
    "llm_enabled": True,
    "llm_provider": "mock",
    "llm_fallback_to_rules": True,
    "write_tools_require_approval": True,
    "mock_dynamic_as_of": True,
    "data_ttl_sec": 300,
    "case_memory_enabled": True,
}


# --------------------------------------------------------------------------- #
# 夹具 / 辅助
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch):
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


@pytest.fixture
async def client() -> Any:
    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client


async def run_sync(client: httpx.AsyncClient, material_id: str = MATERIAL) -> dict:
    response = await client.post("/agent/run", json={"material_id": material_id, "sync": True})
    assert response.status_code == 200, response.text
    return response.json()


async def select(client: httpx.AsyncClient, trace_id: str, rec_id: str = "R-001") -> dict:
    response = await client.post(f"/agent/{trace_id}/select", json={"rec_id": rec_id})
    assert response.status_code == 200, response.text
    return response.json()


class _NLUClient(LLMClient):
    """只用于 NLU 的假客户端：真实 parse_task 仍走 call_llm_checked + Pydantic 校验。"""

    provider = "mock"
    model = "nlu-fake"

    def __init__(self, intent: str) -> None:
        self.intent = intent

    async def invoke(self, node: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert node == "parse_task"
        return {
            "material_id": str(payload.get("material_id") or MATERIAL),
            "intent": self.intent,
            "focus_systems": ["ERP", "WMS"],
            "time_range": None,
            "question": payload.get("message"),
        }

    def health(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "available": True,
            "llm_enabled": True,
            "fallback_enabled": True,
        }


def _patch_nlu(monkeypatch: pytest.MonkeyPatch, intent: str) -> None:
    monkeypatch.setattr(routes_agent, "build_llm_client", lambda config=None: _NLUClient(intent))


# --------------------------------------------------------------------------- #
# /agent/run 与 /agent/{trace_id}
# --------------------------------------------------------------------------- #


async def test_agent_run_sync_returns_diagnosis(client: httpx.AsyncClient):
    body = await run_sync(client)

    assert body["material_id"] == MATERIAL
    assert body["status"] == "waiting_selection"
    assert body["llm_mode"] == "llm"
    assert body["trace_id"].startswith("T-")
    conflict_types = {conflict["conflict_type"] for conflict in body["conflicts"]}
    assert {"planned_vs_physical", "wip_not_ready", "supplier_delay_unreflected"} <= conflict_types
    assert len(body["conflicts"]) >= 3
    assert len(body["recommendations"]) >= 2
    for rec in body["recommendations"]:
        assert rec["read_only"] is False
        assert rec["tool_name"]
        assert rec["tool_args"]
        assert rec["evidence_refs"]
        assert 0.0 <= rec["confidence"] <= 1.0
    for rec in body["auxiliary_recommendations"]:
        assert rec["read_only"] is True
    assert body["task_spec"]["parse_source"] == "api"


async def test_agent_run_async_polls_to_waiting_selection(client: httpx.AsyncClient):
    response = await client.post("/agent/run", json={"material_id": MATERIAL})
    assert response.status_code == 200, response.text
    created = response.json()
    assert created["status"] == "running"
    trace_id = created["trace_id"]

    body: dict = {}
    for _ in range(100):
        await asyncio.sleep(0.05)
        polled = await client.get(f"/agent/{trace_id}")
        assert polled.status_code == 200
        body = polled.json()
        if body["status"] not in {"running", "executing"}:
            break
    assert body["status"] == "waiting_selection"
    assert body["conflicts"]


async def test_get_agent_and_missing_trace_404(client: httpx.AsyncClient):
    body = await run_sync(client)
    response = await client.get(f"/agent/{body['trace_id']}")
    assert response.status_code == 200
    fetched = response.json()
    assert fetched["trace_id"] == body["trace_id"]
    assert fetched["status"] == "waiting_selection"
    assert fetched["recommendations"] == body["recommendations"]

    missing = await client.get("/agent/T-19990101-0001")
    assert missing.status_code == 404
    assert "不存在" in missing.json()["detail"]


# --------------------------------------------------------------------------- #
# select 前置与 409（§12.4）
# --------------------------------------------------------------------------- #


async def test_select_409_when_waiting_approval_and_404_for_unknown(client: httpx.AsyncClient):
    body = await run_sync(client)
    trace_id = body["trace_id"]
    selected = await select(client, trace_id, "R-001")
    assert selected["status"] == "waiting_approval"
    assert selected["approval_status"] == "pending"

    second = await client.post(f"/agent/{trace_id}/select", json={"rec_id": "R-002"})
    assert second.status_code == 409
    assert "cancel" in second.json()["detail"]

    fresh = await run_sync(client)
    bad_rec = await client.post(f"/agent/{fresh['trace_id']}/select", json={"rec_id": "R-999"})
    assert bad_rec.status_code == 404

    bad_trace = await client.post("/agent/T-19990101-0001/select", json={"rec_id": "R-001"})
    assert bad_trace.status_code == 404


# --------------------------------------------------------------------------- #
# /dashboard/{material_id}
# --------------------------------------------------------------------------- #


async def test_dashboard_returns_four_systems_and_conflicts(client: httpx.AsyncClient):
    response = await client.get(f"/dashboard/{MATERIAL}")
    assert response.status_code == 200
    body = response.json()
    assert body["material_id"] == MATERIAL
    assert set(body["systems"]) == {"ERP", "WMS", "MES", "SRM"}
    for system, view in body["systems"].items():
        assert view["system"] == system
        assert view["source_status"] in {"fresh", "stale", "missing"}
        assert view["payload"]
        assert view["age_sec"] >= 0
    conflict_types = {conflict["conflict_type"] for conflict in body["conflicts"]}
    assert conflict_types == {
        "planned_vs_physical",
        "wip_not_ready",
        "supplier_delay_unreflected",
        "reservation_mismatch",
    }
    assert body["conflict_count"] == len(body["conflicts"]) == 4
    for conflict in body["conflicts"]:
        assert conflict["evidence"] and conflict["evidence_detail"]
        assert conflict["severity"] in {"low", "medium", "high"}


# --------------------------------------------------------------------------- #
# 审批：pending / approve / reject / cancel / escalate / retry
# --------------------------------------------------------------------------- #


async def test_pending_and_approve_completes_agent(client: httpx.AsyncClient):
    body = await run_sync(client)
    trace_id = body["trace_id"]
    await select(client, trace_id, "R-001")

    pending = await client.get("/approval/pending")
    assert pending.status_code == 200
    pending_body = pending.json()
    assert pending_body["count"] == 1
    item = pending_body["items"][0]
    assert item["trace_id"] == trace_id
    assert item["status"] == "pending"
    assert item["execution_state"] == "idle"
    assert item["tool_name"] == "wms.transfer_stock"
    assert item["args_hash"]
    request_id = item["request_id"]

    approved = await client.post(f"/approval/{request_id}/approve", json={"approver": "api-tester"})
    assert approved.status_code == 200, approved.text
    payload = approved.json()
    assert payload["request"]["status"] == "approved"
    assert payload["request"]["execution_state"] == "used"
    assert payload["request"]["approver"] == "api-tester"
    assert payload["agent"]["status"] == "completed"
    assert payload["agent"]["approval_status"] == "approved"
    result = payload["agent"]["final_action_result"]
    assert result and result["ok"] is True
    assert result["new_physical_available"] == 40
    assert result["new_other_warehouse_qty"] == 0
    assert "未回写" in payload["agent"]["verify_result"]["note"]

    assert (await client.get("/approval/pending")).json()["count"] == 0
    final = (await client.get(f"/agent/{trace_id}")).json()
    assert final["status"] == "completed"
    assert final["verify_result"] is not None


async def test_reject_endpoint(client: httpx.AsyncClient):
    body = await run_sync(client)
    trace_id = body["trace_id"]
    selected = await select(client, trace_id, "R-001")
    request_id = selected["approval_request_id"]

    response = await client.post(f"/approval/{request_id}/reject", json={"reason": "参数不合理"})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["request"]["status"] == "rejected"
    assert payload["request"]["reason"] == "参数不合理"
    assert payload["agent"]["status"] == "rejected"
    assert payload["agent"]["approval_status"] == "rejected"
    assert payload["agent"]["final_action_result"] is None


async def test_cancel_endpoint_restores_selection_and_allows_reselect(client: httpx.AsyncClient):
    body = await run_sync(client)
    trace_id = body["trace_id"]
    selected = await select(client, trace_id, "R-001")
    old_request_id = selected["approval_request_id"]

    response = await client.post(f"/approval/{old_request_id}/cancel")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["request"]["status"] == "cancelled"
    assert payload["agent"]["status"] == "waiting_selection"
    assert payload["agent"]["selected_rec"] is None
    assert payload["agent"]["approval_status"] == "cancelled"
    assert payload["agent"]["approval_request_id"] is None
    assert (await client.get("/approval/pending")).json()["count"] == 0

    reselected = await select(client, trace_id, "R-002")
    assert reselected["status"] == "waiting_approval"
    assert reselected["approval_request_id"] != old_request_id
    pending = (await client.get("/approval/pending")).json()
    assert [item["request_id"] for item in pending["items"]] == [reselected["approval_request_id"]]


async def test_escalate_endpoint(client: httpx.AsyncClient):
    body = await run_sync(client)
    trace_id = body["trace_id"]
    selected = await select(client, trace_id, "R-001")
    request_id = selected["approval_request_id"]

    response = await client.post(f"/approval/{request_id}/escalate", json={"reason": "需人工判断"})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["request"]["status"] == "escalated"
    assert payload["agent"]["status"] == "escalated"
    assert payload["agent"]["approval_status"] == "escalated"
    assert payload["agent"]["escalation_reason"] == "需人工判断"
    assert payload["agent"]["final_action_result"] is None


async def test_retry_endpoint_after_failed_execution(client: httpx.AsyncClient):
    body = await run_sync(client)
    trace_id = body["trace_id"]
    selected = await select(client, trace_id, "R-001")
    request_id = selected["approval_request_id"]

    set_simulation("WMS", "error")
    failed = await client.post(f"/approval/{request_id}/approve", json={"approver": "api-tester"})
    assert failed.status_code == 200, failed.text
    failed_payload = failed.json()
    assert failed_payload["agent"]["status"] == "failed"
    assert failed_payload["request"]["status"] == "approved"
    assert failed_payload["request"]["execution_state"] == "failed"
    assert failed_payload["request"]["retry_count"] == 0

    clear_simulations()
    retried = await client.post(f"/approval/{request_id}/retry")
    assert retried.status_code == 200, retried.text
    retried_payload = retried.json()
    assert retried_payload["agent"]["status"] == "completed"
    assert retried_payload["agent"]["final_action_result"]["ok"] is True
    assert retried_payload["request"]["execution_state"] == "used"
    assert retried_payload["request"]["retry_count"] == 1

    # 已成功的审批不可再次重试（状态冲突 → 409）。
    again = await client.post(f"/approval/{request_id}/retry")
    assert again.status_code == 409

    missing = await client.post("/approval/REQ-not-exist/approve")
    assert missing.status_code == 404


# --------------------------------------------------------------------------- #
# /audit/{trace_id} 与只读追问（§8.3 / §12.3 / §17.6 / §17.9）
# --------------------------------------------------------------------------- #


async def test_audit_trace_contains_tool_and_llm_logs(client: httpx.AsyncClient):
    body = await run_sync(client)
    trace_id = body["trace_id"]
    selected = await select(client, trace_id, "R-001")
    await client.post(f"/approval/{selected['approval_request_id']}/approve", json={"approver": "api-tester"})

    response = await client.get(f"/audit/{trace_id}")
    assert response.status_code == 200
    audit = response.json()
    assert audit["trace_id"] == trace_id
    assert audit["status"] == "completed"
    assert [step["node"] for step in audit["steps"]][:4] == [
        "observe",
        "detect_conflict",
        "cross_validate",
        "recommend",
    ]
    assert audit["verify_result"] is not None
    assert audit["summary"]
    assert audit["case_memory_refs"]

    audit_log = audit["audit_log"]
    assert len(audit_log) >= 5  # 4 个只读 + 1 个写
    for row in audit_log:
        assert uuid.UUID(row["id"]).version == 4  # §17.6 audit_log.id 为 UUID4
        assert row["trace_id"] == trace_id
        assert row["result_status"] in {"started", "success", "fail", "approval_required", "invalid_token"}
    write_rows = [row for row in audit_log if row["tool"] == "wms.transfer_stock"]
    assert [row["result_status"] for row in write_rows] == ["success"]

    llm_log = audit["llm_call_log"]
    assert len(llm_log) == 4  # plan_observation / hypothesize_conflicts / propose_recommendations / reflect
    for row in llm_log:
        assert row["provider"] == "mock"
        assert row["model"]
        assert len(row["prompt_hash"]) == 64
        assert row["status"] == "success"
        assert row["output_json"] is not None
        assert row["input_json"] is not None


async def test_audit_ask_is_read_only_and_does_not_change_status(client: httpx.AsyncClient):
    body = await run_sync(client)
    trace_id = body["trace_id"]
    selected = await select(client, trace_id, "R-001")
    await client.post(f"/approval/{selected['approval_request_id']}/approve", json={"approver": "api-tester"})

    with connect() as conn:
        before_audit_count = conn.execute("SELECT COUNT(*) AS c FROM audit_log WHERE trace_id=?", (trace_id,)).fetchone()["c"]
    before_state = runtime.get_state(trace_id)

    response = await client.post(
        f"/audit/{trace_id}/ask",
        json={"question": "为什么 planned_vs_physical 是 high？"},
    )
    assert response.status_code == 200
    answer = response.json()
    assert answer["trace_id"] == trace_id
    assert answer["read_only"] is True
    assert answer["answer"]
    assert answer["evidence_refs"]
    assert answer["llm_mode"] in {"llm", "rule_fallback"}

    after_state = runtime.get_state(trace_id)
    assert after_state["status"] == before_state["status"] == "completed"
    assert after_state.get("selected_rec") == before_state.get("selected_rec") == "R-001"
    assert after_state.get("last_updated_at") == before_state.get("last_updated_at")
    with connect() as conn:
        after_audit_count = conn.execute("SELECT COUNT(*) AS c FROM audit_log WHERE trace_id=?", (trace_id,)).fetchone()["c"]
    assert after_audit_count == before_audit_count  # 追问不调用任何工具

    missing = await client.post("/audit/T-19990101-0001/ask", json={"question": "x"})
    assert missing.status_code == 404


# --------------------------------------------------------------------------- #
# /llm/health（§12.3 / §9.5）
# --------------------------------------------------------------------------- #


async def test_llm_health_reports_provider_and_fallback(client: httpx.AsyncClient):
    response = await client.get("/llm/health")
    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "mock"
    assert body["model"] == CONFIG["llm_model"]
    assert body["available"] is True
    assert body["llm_enabled"] is True
    assert body["fallback_enabled"] is True
    assert body["fallback_to_rules"] is True


# --------------------------------------------------------------------------- #
# /agent/chat：diagnose + EXPLAIN / APPROVE 双意图（§9.1 nlu / §12.3）
# --------------------------------------------------------------------------- #


async def test_chat_diagnose_with_mock_llm(client: httpx.AsyncClient):
    response = await client.post(
        "/agent/chat",
        json={"message": "请诊断 MAT-001 的四系统状态一致性", "sync": True},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "waiting_selection"
    assert body["task_spec"]["material_id"] == MATERIAL
    assert body["task_spec"]["intent"] == TaskIntent.DIAGNOSE.value
    assert body["task_spec"]["parse_source"] == "llm"
    assert body["conflicts"]


async def test_chat_explain_intent_routes_to_readonly_answer(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
):
    diagnosed = await run_sync(client)
    trace_id = diagnosed["trace_id"]
    _patch_nlu(monkeypatch, "explain")

    response = await client.post(
        "/agent/chat",
        json={"message": f"为什么 {trace_id} 的 planned_vs_physical 是 high？"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["intent"] == TaskIntent.EXPLAIN.value
    assert body["trace_id"] == trace_id
    assert body["read_only"] is True
    assert body["answer"]
    assert body["evidence_refs"]
    assert body["task_spec"]["parse_source"] == "llm"

    # EXPLAIN 但消息中缺少 trace_id → 400。
    no_trace = await client.post("/agent/chat", json={"message": "为什么库存不一致"})
    assert no_trace.status_code == 400


async def test_chat_approve_intent_triggers_approval(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
):
    diagnosed = await run_sync(client)
    trace_id = diagnosed["trace_id"]
    selected = await select(client, trace_id, "R-001")
    request_id = selected["approval_request_id"]
    _patch_nlu(monkeypatch, "approve")

    response = await client.post("/agent/chat", json={"message": f"审批通过 {trace_id}"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["intent"] == TaskIntent.APPROVE.value
    assert body["trace_id"] == trace_id
    assert body["approval_request_id"] == request_id
    assert body["status"] == "completed"
    assert body["agent"]["final_action_result"]["ok"] is True

    # 没有待审批请求时 APPROVE → 404。
    empty = await run_sync(client)
    _patch_nlu(monkeypatch, "approve")
    no_pending = await client.post("/agent/chat", json={"message": f"审批通过 {empty['trace_id']}"})
    assert no_pending.status_code == 404


async def test_chat_without_material_id_asks_for_clarification(client: httpx.AsyncClient):
    response = await client.post("/agent/chat", json={"message": "帮我看看库存情况"})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "物料" in detail["message"]
    assert detail["task_spec"]["material_id"] is None
