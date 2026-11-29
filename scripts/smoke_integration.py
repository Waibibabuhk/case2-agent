r"""端到端集成冒烟：diagnose → select → approve → execute → verify。

用法（项目根目录）：
    .\.venv\Scripts\python.exe scripts\smoke_integration.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


async def main() -> int:
    from app.agent import runtime
    from app.approval.store import ApprovalStore
    from app.config import CONFIG

    runtime.bootstrap()
    state = await runtime.create_run("MAT-001")
    trace_id = state["trace_id"]
    print(f"[1] trace_id = {trace_id}, status = {state['status']}")

    state = await runtime.run_diagnose(trace_id)
    print(f"[2] diagnose status = {state['status']}, llm_mode = {state['llm_mode']}")
    print("    conflicts:")
    for conflict in state["conflicts"]:
        print(
            f"      - {conflict.conflict_type:<28} severity={conflict.severity.value:<6} "
            f"dq={conflict.data_quality_warning} earliest={conflict.earliest_available_time}"
        )
    print("    hypotheses:", [(h.hypothesis_id, h.conflict_id, round(h.confidence, 2)) for h in state["conflict_hypotheses"]])
    print("    primary recommendations:")
    for rec in state["recommendations"]:
        print(
            f"      - {rec.rec_id} {rec.action_type:<26} conf={rec.confidence:.2f} "
            f"risk={rec.risk_level} read_only={rec.read_only} args={rec.tool_args}"
        )
    print("    auxiliary:", [(r.rec_id, r.action_type, round(r.confidence, 2)) for r in state["auxiliary_recommendations"]])
    print("    case_memory_refs:", state["case_memory_refs"])

    if not state["recommendations"]:
        print("!! 没有主建议，集成冒烟失败")
        return 1

    chosen = state["recommendations"][0]
    state = await runtime.select_recommendation(trace_id, chosen.rec_id)
    print(f"[3] select {chosen.rec_id} → status = {state['status']}, approval_status = {state.get('approval_status')}")
    request_id = state.get("approval_request_id")
    if request_id is None:
        print("!! select 后未进入 waiting_approval，集成冒烟失败")
        return 1

    store = ApprovalStore(secret_key=CONFIG["SECRET_KEY"])
    request = store.approve(request_id, approver="demo-user")
    print(f"[4] approve {request.request_id} → {request.status}, expires_at = {request.expires_at}")

    state = await runtime.resume_after_decision(trace_id, request_id, "approved")
    print(f"[5] resume → status = {state['status']}, approval_status = {state['approval_status']}")
    print("    final_action_result:", state.get("final_action_result"))
    print("    verify_result:", state.get("verify_result"))
    print("    summary:", state.get("summary"))
    print("    case_memory_refs:", state["case_memory_refs"])
    return 0 if state["status"] == "completed" else 1


if __name__ == "__main__":
    os.environ.setdefault("CASE2_DB_PATH", str(PROJECT_ROOT / "data" / "smoke.db"))
    raise SystemExit(asyncio.run(main()))
