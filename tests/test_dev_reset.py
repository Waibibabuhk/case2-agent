"""演示态重置 API 测试（POST /dev/reset）。

背景：§7.4 要求 Mock 写操作在进程内保持 MOCK_OVERRIDES 会话一致，
因此重复演示同一物料前必须能清空会话态；这是演示可用性的一部分。
"""

from __future__ import annotations

import httpx
import pytest

from app.db import reset_db
from app.gateway import mock_store


@pytest.fixture(autouse=True)
def _fresh_db():
    reset_db()
    mock_store.reset_mock_store()
    yield
    mock_store.reset_mock_store()


@pytest.fixture
def client():
    from app.agent import runtime
    from app.main import app

    runtime.bootstrap()
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


async def test_dev_reset_clears_session_overrides(client: httpx.AsyncClient):
    async with client:
        dashboard_before = (await client.get("/dashboard/MAT-001")).json()
        assert dashboard_before["systems"]["WMS"]["payload"]["physical_available"] == 0

        # 走一遍调拨（写操作只写 overrides，不改 JSON）
        run = (await client.post("/agent/run", json={"material_id": "MAT-001", "sync": True})).json()
        trace_id = run["trace_id"]
        rec = next(item for item in run["recommendations"] if item["action_type"] == "cross_warehouse_transfer")
        selected = (await client.post(f"/agent/{trace_id}/select", json={"rec_id": rec["rec_id"]})).json()
        await client.post(f"/approval/{selected['approval_request_id']}/approve", json={"approver": "tester"})

        dashboard_after = (await client.get("/dashboard/MAT-001")).json()
        assert dashboard_after["systems"]["WMS"]["payload"]["physical_available"] == 40
        assert dashboard_after["conflict_count"] < dashboard_before["conflict_count"]

        reset = (await client.post("/dev/reset")).json()
        assert reset["ok"] is True

        dashboard_reset = (await client.get("/dashboard/MAT-001")).json()
        assert dashboard_reset["systems"]["WMS"]["payload"]["physical_available"] == 0
        assert dashboard_reset["conflict_count"] == dashboard_before["conflict_count"]
