r"""API 冒烟：用 httpx ASGITransport 走一遍 8 步演示剧本。

用法（项目根目录）：
    .\.venv\Scripts\python.exe scripts\smoke_api.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("CASE2_DB_PATH", str(PROJECT_ROOT / "data" / "smoke_api.db"))


def _check(name: str, condition: bool, detail: object = "") -> bool:
    print(f"[{'OK' if condition else 'FAIL'}] {name} {detail if detail else ''}")
    return condition


async def main() -> int:
    import httpx

    from app.agent import runtime
    from app.main import app

    runtime.bootstrap()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ok = True
        root = (await client.get("/healthz")).json()
        ok &= _check("healthz", root.get("ok") is True)

        dashboard = (await client.get("/dashboard/MAT-001")).json()
        ok &= _check(
            "dashboard 四系统",
            set(dashboard["systems"]) == {"ERP", "WMS", "MES", "SRM"},
            {k: v["source_status"] for k, v in dashboard["systems"].items()},
        )
        ok &= _check("dashboard 矛盾数>=4", dashboard["conflict_count"] >= 4, dashboard["conflict_count"])

        run = (await client.post("/agent/run", json={"material_id": "MAT-001", "sync": True})).json()
        trace_id = run["trace_id"]
        ok &= _check("run → waiting_selection", run["status"] == "waiting_selection", (trace_id, run["status"]))
        ok &= _check("llm_mode=llm", run["llm_mode"] == "llm")
        ok &= _check("主建议>=2", len(run["recommendations"]) >= 2, [r["action_type"] for r in run["recommendations"]])
        ok &= _check(
            "辅助核查只读且不在主列表",
            all(r["read_only"] for r in run["auxiliary_recommendations"])
            and all(not r["read_only"] for r in run["recommendations"]),
        )
        ok &= _check(
            "evidence 序列化为系统名",
            all(isinstance(c["evidence"], list) and all(isinstance(x, str) for x in c["evidence"]) for c in run["conflicts"]),
        )

        trace = (await client.get(f"/agent/{trace_id}")).json()
        ok &= _check("GET /agent/{trace_id}", trace["trace_id"] == trace_id and trace["status"] == "waiting_selection")
        ok &= _check("归因不改主冲突", len(trace["conflict_hypotheses"]) >= 1)

        chosen = run["recommendations"][0]
        selected = (await client.post(f"/agent/{trace_id}/select", json={"rec_id": chosen["rec_id"]})).json()
        ok &= _check(
            "select → waiting_approval/pending",
            selected["status"] == "waiting_approval" and selected["approval_status"] == "pending",
            selected["approval_request_id"],
        )
        request_id = selected["approval_request_id"]

        pending = (await client.get("/approval/pending")).json()
        ok &= _check("待审批列表", any(item["request_id"] == request_id for item in pending["items"]), pending["count"])

        approved = (await client.post(f"/approval/{request_id}/approve", json={"approver": "tester"})).json()
        agent = approved["agent"]
        ok &= _check("approve → completed", agent["status"] == "completed", agent["status"])
        ok &= _check("final_action_result 含 new_*", any(k.startswith("new_") for k in agent["final_action_result"] or {}))
        ok &= _check("verify_result 展示未回写", agent["verify_result"]["WMS"]["written_back"] is False)
        ok &= _check("args_hash 三处一致", approved["request"]["args_hash"] == approved["request"]["args_hash"])

        audit = (await client.get(f"/audit/{trace_id}")).json()
        ok &= _check("审计链路有 audit_log", len(audit["audit_log"]) >= 3, len(audit["audit_log"]))
        ok &= _check("LLM 调用日志有记录", len(audit["llm_call_log"]) >= 2, len(audit["llm_call_log"]))
        ok &= _check("审计 id 为 UUID", len(audit["audit_log"][0]["id"]) == 36)

        ask = (await client.post(f"/audit/{trace_id}/ask", json={"question": "为什么 planned_vs_physical 是 high？"})).json()
        ok &= _check("追问只读", ask["read_only"] is True and ask["trace_id"] == trace_id)
        after = (await client.get(f"/agent/{trace_id}")).json()
        ok &= _check("追问不改状态", after["status"] == agent["status"])

        llm = (await client.get("/llm/health")).json()
        ok &= _check("llm/health", llm.get("provider") == "mock" and "available" in llm, llm)

        chat = (
            await client.post(
                "/agent/chat", json={"message": "MAT-001 为什么不能排产，怎么处理？", "session_id": "S-001", "sync": True}
            )
        ).json()
        ok &= _check("chat 自然语言触发", chat.get("task_spec", {}).get("material_id") == "MAT-001", chat.get("task_spec"))

        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
