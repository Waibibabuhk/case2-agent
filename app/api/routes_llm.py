"""LLM 健康检查 API（说明书 §12.3 / §9.5）。

对真实 provider（openai_compatible / qwen / local）会额外做一次轻量探测：
请求 `{base_url}/models`，避免“配置了但端点不可达”时仍显示可用。
探测失败不阻塞流程：Agent 会自动 rule_fallback（说明书 §11）。
"""

from __future__ import annotations

from typing import Any

import httpx
from fastapi import APIRouter

from app.agent.llm_client import build_llm_client
from app.config import CONFIG

router = APIRouter(prefix="/llm", tags=["llm"])


@router.get("/health")
async def health() -> dict[str, Any]:
    client = build_llm_client()
    report = dict(client.health())
    report.update(
        {
            "llm_enabled": bool(CONFIG["llm_enabled"]),
            "fallback_enabled": bool(CONFIG["llm_fallback_to_rules"]),
            "fallback_to_rules": bool(CONFIG["llm_fallback_to_rules"]),
            "model": CONFIG["llm_model"],
            "provider": CONFIG["llm_provider"],
        }
    )

    # mock 模式无需探测；真实 provider 探测端点可达性（3 秒超时，失败只标记不抛错）
    if report["provider"] != "mock" and report.get("available"):
        base_url = str(CONFIG.get("llm_base_url") or "").rstrip("/")
        if not base_url:
            report["available"] = False
            report["reachable"] = False
            report["detail"] = "未配置 llm_base_url，将使用规则兜底"
        else:
            try:
                async with httpx.AsyncClient(timeout=3.0) as probe:
                    response = await probe.get(f"{base_url}/models")
                report["reachable"] = response.status_code < 500
                report["probe_status"] = response.status_code
                if not report["reachable"]:
                    report["available"] = False
                    report["detail"] = f"模型端点返回 {response.status_code}，将使用规则兜底"
            except httpx.HTTPError as exc:
                report["reachable"] = False
                report["available"] = False
                report["detail"] = f"模型端点不可达（{type(exc).__name__}），将使用规则兜底"
    elif report["provider"] == "mock":
        report["reachable"] = True
        report["detail"] = "模拟模型（离线演示），不会调用真实模型"

    return report
