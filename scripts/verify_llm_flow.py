r"""真实 LLM 版全流程验证：触发诊断 → 轮询 → 采纳 → 审批 → 复盘 → 追问。

用于 LM Studio / Ollama 等真实模型环境（推理较慢，因此用异步触发 + 轮询）。
用法（PowerShell）：
    $env:CASE2_API_URL='http://127.0.0.1:8001'
    .\.venv\Scripts\python.exe scripts\verify_llm_flow.py
"""

from __future__ import annotations

import os
import sys
import time

import httpx

API = os.environ.get("CASE2_API_URL", "http://127.0.0.1:8001")
POLL_INTERVAL = float(os.environ.get("CASE2_POLL_SEC", "20"))
DIAGNOSE_TIMEOUT = float(os.environ.get("CASE2_DIAGNOSE_TIMEOUT_SEC", "1800"))
RESUME_TIMEOUT = float(os.environ.get("CASE2_RESUME_TIMEOUT_SEC", "900"))
ASK_TIMEOUT = float(os.environ.get("CASE2_ASK_TIMEOUT_SEC", "900"))


def wait_status(client: httpx.Client, trace_id: str, targets: set[str], timeout: float, label: str) -> dict:
    started = time.time()
    last = ""
    while time.time() - started < timeout:
        state = client.get(f"{API}/agent/{trace_id}").json()
        status = state.get("status")
        if status != last:
            print(f"  [{int(time.time() - started)}s] {label}: status={status}")
            last = status
        if status in targets:
            return state
        if status in {"failed", "rejected", "escalated"} and status not in targets:
            print(f"  {label} 结束于非预期状态: {status}")
            return state
        time.sleep(POLL_INTERVAL)
    print(f"  {label} 超时（{timeout}s）")
    return client.get(f"{API}/agent/{trace_id}").json()


def main() -> int:
    client = httpx.Client(timeout=ASK_TIMEOUT + 60)
    health = client.get(f"{API}/llm/health").json()
    print("健康检查:", {k: health.get(k) for k in ("provider", "model", "available", "reachable")})

    started = time.time()
    run = client.post(f"{API}/agent/run", json={"material_id": "MAT-001", "sync": False}).json()
    trace = run["trace_id"]
    print(f"已触发诊断: trace={trace}（异步，R1-14B 预计 15~20 分钟）")

    state = wait_status(client, trace, {"waiting_selection", "escalated", "failed"}, DIAGNOSE_TIMEOUT, "诊断")
    print(f"诊断完成: {int(time.time() - started)}s，矛盾={len(state.get('conflicts') or [])}，"
          f"归因={len(state.get('conflict_hypotheses') or [])}，主建议={len(state.get('recommendations') or [])}")
    for hp in state.get("conflict_hypotheses") or []:
        print(f"  归因[{hp['source']}] {hp['root_cause']}")
    for rec in state.get("recommendations") or []:
        print(f"  建议 {rec['rec_id']} {rec['action_type']} 来源={rec['source']} 置信度={rec['confidence']}")

    if state.get("status") != "waiting_selection" or not state.get("recommendations"):
        print("没有可采纳建议，结束")
        return 1

    chosen = state["recommendations"][0]
    selected = client.post(f"{API}/agent/{trace}/select", json={"rec_id": chosen["rec_id"]}).json()
    print(f"\n采纳 {chosen['rec_id']} -> status={selected['status']} approval={selected.get('approval_status')}")

    if selected.get("approval_request_id"):
        approved = client.post(
            f"{API}/approval/{selected['approval_request_id']}/approve", json={"approver": "LLM 验证"}
        ).json()
        print(f"审批+执行: status={approved['agent']['status']} final={approved['agent']['final_action_result']}")
        print(f"真实模型复盘: {approved['agent']['summary']}")

    question = "为什么「计划齐套 vs 实物无货」是“高”严重度？"
    a1 = client.post(f"{API}/audit/{trace}/ask", json={"question": question}).json()
    print(f"\n真实模型追问（模式={a1['llm_mode']}）:\n  {a1['answer']}")

    audit = client.get(f"{API}/audit/{trace}").json()
    print("\nLLM 审计:")
    for row in audit["llm_call_log"]:
        print(f"  {row['node']:<24} provider={row['provider']:<12} {row['status']:<8} {row['latency_ms']}ms")
    print(f"\n总耗时: {int(time.time() - started)}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
