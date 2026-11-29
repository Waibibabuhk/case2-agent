r"""真实大模型（Ollama / OpenAI 兼容端点）冒烟：逐节点验证结构化输出与整链路。

用法（PowerShell，先在同一个进程环境里指向 Ollama）：
    $env:CASE2_LLM_PROVIDER='openai_compatible'
    $env:CASE2_LLM_BASE_URL='http://127.0.0.1:11434/v1'
    $env:CASE2_LLM_MODEL='qwen2.5:3b'
    $env:LLM_API_KEY='ollama'
    $env:CASE2_LLM_TIMEOUT_SEC='180'
    $env:CASE2_DB_PATH="$PWD\data\real_llm.db"
    .\.venv\Scripts\python.exe scripts\real_llm_smoke.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("CASE2_DB_PATH", str(PROJECT_ROOT / "data" / "real_llm.db"))


async def main() -> int:
    from app.agent import runtime
    from app.agent.llm_client import build_llm_client
    from app.agent.nlu import parse_task
    from app.db import reset_db
    from app.models.domain import TaskIntent, TaskSpec

    reset_db()
    runtime.bootstrap()
    client = build_llm_client()
    print("健康检查:", client.health())

    # ---------- 1) NLU ----------
    task = await parse_task(client, "MAT-001 为什么不能排产，怎么处理？", "S-001")
    print(f"[NLU] material={task.material_id} intent={task.intent.value} source={task.parse_source}")

    # ---------- 2) 完整诊断（含 observe / 归因 / 建议）----------
    spec = TaskSpec(
        session_id="S-001",
        material_id="MAT-001",
        intent=TaskIntent.DIAGNOSE,
        parse_source="api",
        raw_message="MAT-001 为什么不能排产，怎么处理？",
    )
    state = await runtime.create_run("MAT-001", task_spec=spec)
    trace_id = state["trace_id"]
    state = await runtime.run_diagnose(trace_id)
    print(f"\n[诊断] trace={trace_id} status={state['status']} llm_mode={state['llm_mode']}")
    print(f"  矛盾 {len(state['conflicts'])} 项，归因 {len(state['conflict_hypotheses'])} 条，"
          f"主建议 {len(state['recommendations'])} 条，辅助 {len(state['auxiliary_recommendations'])} 条")
    for hypothesis in state["conflict_hypotheses"]:
        print(f"  归因 {hypothesis.hypothesis_id} [{hypothesis.conflict_id}]: {hypothesis.root_cause} "
              f"(来源={hypothesis.source}, 把握={hypothesis.confidence:.2f})")
    for rec in state["recommendations"]:
        print(f"  主建议 {rec.rec_id} {rec.action_type} 来源={rec.source} 置信度={rec.confidence:.2f} args={rec.tool_args}")
    print(f"  llm_trace={state.get('llm_trace')}")
    print(f"  llm_error={state.get('llm_error')}")

    # ---------- 3) 采纳 + 审批 + 执行 ----------
    if state["recommendations"]:
        from app.approval.store import ApprovalStore
        from app.config import CONFIG

        chosen = state["recommendations"][0]
        state = await runtime.select_recommendation(trace_id, chosen.rec_id)
        print(f"\n[采纳] {chosen.rec_id} -> status={state['status']} approval={state.get('approval_status')}")
        request_id = state.get("approval_request_id")
        if request_id:
            store = ApprovalStore(secret_key=CONFIG["SECRET_KEY"])
            store.approve(request_id, approver="真实模型演示")
            state = await runtime.resume_after_decision(trace_id, request_id, "approved")
            print(f"[执行] status={state['status']} final={state.get('final_action_result')}")
            print(f"[复盘] {state.get('summary')}")

    # ---------- 4) 追问 ----------
    from app.api.routes_audit import answer_question

    answer = await answer_question(trace_id, "为什么「计划齐套 vs 实物无货」是“高”严重度？")
    print(f"\n[追问] 模式={answer['llm_mode']}")
    print(f"  回答：{answer['answer']}")
    print(f"  证据：{answer['evidence_refs']}")

    # ---------- 5) 审计汇总 ----------
    import sqlite3

    conn = sqlite3.connect(os.environ["CASE2_DB_PATH"])
    print("\n[LLM 审计]")
    for node, provider, model, status, latency, error in conn.execute(
        "SELECT node, provider, model, status, latency_ms, error FROM llm_call_log ORDER BY timestamp"
    ):
        print(f"  {node}: provider={provider} model={model} status={status} {latency}ms error={error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
