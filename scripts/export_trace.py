r"""从真实运行导出示例 Trace（tests/fixtures/example_trace.json，测试用 fixture）。

用途：满足验收 §17.11“示例 Trace 可被 Pydantic 反序列化；conflicts 非空且 hypothesis 引用有效；
tool_args 与 ApprovalRequest.args 哈希一致”。示例不是手写，而是跑一遍 8 步剧本后导出。

用法（项目根目录）：
    .\.venv\Scripts\python.exe scripts\export_trace.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("CASE2_DB_PATH", str(PROJECT_ROOT / "data" / "example_trace.db"))


async def main() -> int:
    from app.agent import runtime
    from app.agent.serialization import to_jsonable
    from app.approval.store import ApprovalStore
    from app.config import CONFIG
    from app.models.domain import TaskIntent, TaskSpec

    runtime.bootstrap()
    task_spec = TaskSpec(
        session_id="S-001",
        material_id="MAT-001",
        intent=TaskIntent.DIAGNOSE,
        parse_source="api",
        raw_message="MAT-001 为什么不能排产，怎么处理？",
    )
    state = await runtime.create_run("MAT-001", task_spec=task_spec)
    trace_id = state["trace_id"]
    state = await runtime.run_diagnose(trace_id)
    rec = state["recommendations"][0]
    selected_rec = rec.rec_id
    state = await runtime.select_recommendation(trace_id, selected_rec)
    request_id = state["approval_request_id"]
    assert request_id is not None

    store = ApprovalStore(secret_key=CONFIG["SECRET_KEY"])
    store.approve(request_id, approver="example-exporter")
    state = await runtime.resume_after_decision(trace_id, request_id, "approved")
    request = store.get(request_id)

    payload = {
        "_comment": "由 scripts/export_trace.py 从真实运行导出：run → select → approve → execute。"
        "压缩为单个 JSON，供 tests/test_example_trace.py 做契约一致性验收。",
        "generated_at": to_jsonable(state.get("last_updated_at")),
        "generator": "scripts/export_trace.py",
        "provider": CONFIG["llm_provider"],
        "material_id": state["material_id"],
        "trace_id": trace_id,
        "selected_rec": selected_rec,
        "state": to_jsonable(dict(state)),
        "approval_request": to_jsonable(request) if request is not None else None,
    }
    target = PROJECT_ROOT / "tests" / "fixtures" / "example_trace.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"exported: {target} ({target.stat().st_size} bytes), status={state['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
