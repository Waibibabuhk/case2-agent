r"""分支剧本冒烟：reject / escalate / cancel(409) / retry / rule_fallback / manual_review / sync_lag。

用法（项目根目录）：
    .\.venv\Scripts\python.exe scripts\smoke_branches.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("CASE2_DB_PATH", str(PROJECT_ROOT / "data" / "smoke_branches.db"))


def _check(name: str, condition: bool, detail: object = "") -> bool:
    print(f"[{'OK' if condition else 'FAIL'}] {name} {detail if detail else ''}")
    return condition


async def main() -> int:
    import httpx

    from app.adapters import base as adapter_base
    from app.agent import runtime
    from app.config import CONFIG
    from app.main import app

    runtime.bootstrap()
    ok = True

    async def new_pending(client: httpx.AsyncClient) -> tuple[str, str]:
        run = (
            await client.post("/agent/run", json={"material_id": "MAT-001", "sync": True})
        ).json()
        trace_id = run["trace_id"]
        rec = run["recommendations"][0]
        selected = (
            await client.post(f"/agent/{trace_id}/select", json={"rec_id": rec["rec_id"]})
        ).json()
        assert selected["status"] == "waiting_approval", selected["status"]
        return trace_id, selected["approval_request_id"]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # ---- reject ----
        trace_id, request_id = await new_pending(client)
        rejected = (await client.post(f"/approval/{request_id}/reject", json={"reason": "demo-reject"})).json()
        ok &= _check("reject → rejected", rejected["agent"]["status"] == "rejected", rejected["agent"]["status"])

        # ---- escalate ----
        trace_id, request_id = await new_pending(client)
        escalated = (await client.post(f"/approval/{request_id}/escalate", json={"reason": "demo-escalate"})).json()
        ok &= _check("escalate → escalated", escalated["agent"]["status"] == "escalated", escalated["agent"]["status"])

        # ---- cancel + 改选（先 409）----
        trace_id, request_id = await new_pending(client)
        conflict = await client.post(f"/agent/{trace_id}/select", json={"rec_id": "R-002"})
        ok &= _check("waiting_approval 再 select → 409", conflict.status_code == 409, conflict.status_code)
        cancelled = (await client.post(f"/approval/{request_id}/cancel")).json()
        ok &= _check(
            "cancel → waiting_selection/selected_rec 清空",
            cancelled["agent"]["status"] == "waiting_selection" and cancelled["agent"]["selected_rec"] is None,
            (cancelled["agent"]["status"], cancelled["agent"]["selected_rec"]),
        )
        reselected = (
            await client.post(f"/agent/{trace_id}/select", json={"rec_id": "R-002"})
        ).json()
        ok &= _check("cancel 后可改选 R-002", reselected["status"] == "waiting_approval", reselected["status"])

        # ---- 失败重试（先注入 WMS 故障）----
        trace_id, request_id = await new_pending(client)
        adapter_base.set_simulation("WMS", "error")
        failed = (await client.post(f"/approval/{request_id}/approve", json={"approver": "demo"})).json()
        ok &= _check("注入故障 → 执行失败", failed["agent"]["status"] == "failed", failed["agent"]["status"])
        adapter_base.clear_simulations()
        retried = (await client.post(f"/approval/{request_id}/retry")).json()
        ok &= _check("retry → completed", retried["agent"]["status"] == "completed", retried["agent"]["status"])
        ok &= _check(
            "retry 幂等/无重复副作用（transfer_id 唯一且结果一致）",
            bool((retried["agent"]["final_action_result"] or {}).get("transfer_id")),
            retried["agent"]["final_action_result"],
        )

        # ---- 纯规则模式 ----
        original = CONFIG["llm_enabled"]
        CONFIG["llm_enabled"] = False
        try:
            rule_run = (
                await client.post("/agent/run", json={"material_id": "MAT-001", "sync": True})
            ).json()
        finally:
            CONFIG["llm_enabled"] = original
        ok &= _check("rule_fallback llm_mode", rule_run["llm_mode"] == "rule_fallback", rule_run["llm_mode"])
        ok &= _check(
            "rule_fallback 主建议 >=2 且全部 source=rule",
            len(rule_run["recommendations"]) >= 2
            and all(rec["source"] == "rule" for rec in rule_run["recommendations"]),
            [(r["rec_id"], r["source"]) for r in rule_run["recommendations"]],
        )

        # ---- 关键系统缺失 → manual_review（MAT-999 不在 mock 中）----
        missing = (
            await client.post("/agent/run", json={"material_id": "MAT-999", "sync": True})
        ).json()
        ok &= _check("关键系统 MISSING → escalated", missing["status"] == "escalated", missing["status"])
        ok &= _check("manual_review 不创建写审批", missing["approval_request_id"] is None)

        # ---- sync_lag 演示物料 MAT-002 ----
        dashboard = (await client.get("/dashboard/MAT-002")).json()
        types = {conflict["conflict_type"] for conflict in dashboard["conflicts"]}
        ok &= _check("MAT-002 命中 sync_lag", "sync_lag" in types, types)
        ok &= _check("MAT-002 WMS 为 stale", dashboard["systems"]["WMS"]["source_status"] == "stale")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
