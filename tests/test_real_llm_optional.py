r"""真实本地模型（Ollama）可选测试。

默认跳过；需要本机已安装并启动 Ollama，且已拉取模型：
    ollama pull qwen2.5:3b

启用方式：
    $env:CASE2_TEST_OLLAMA='1'
    .\.venv\Scripts\python.exe -m pytest tests\test_real_llm_optional.py -q

也可以用环境变量覆盖端点/模型：
    $env:CASE2_TEST_OLLAMA_BASE_URL='http://127.0.0.1:11434/v1'
    $env:CASE2_TEST_OLLAMA_MODEL='qwen2.5:7b'
"""

from __future__ import annotations

import os

import pytest

from app.agent.llm_client import build_llm_client, call_llm_checked
from app.agent.nlu import parse_task
from app.agent.validators import ReflectOutput
from app.db import reset_db

_ENABLED = os.environ.get("CASE2_TEST_OLLAMA", "").strip().lower() in {"1", "true", "yes", "on"}
BASE_URL = os.environ.get("CASE2_TEST_OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
MODEL = os.environ.get("CASE2_TEST_OLLAMA_MODEL", "qwen2.5:3b")

pytestmark = pytest.mark.skipif(
    not _ENABLED,
    reason="未启用真实模型测试（设置 CASE2_TEST_OLLAMA=1，并确保 Ollama 已启动）",
)


@pytest.fixture()
def real_config(monkeypatch: pytest.MonkeyPatch) -> dict:
    reset_db()
    monkeypatch.setenv("OLLAMA_TEST_KEY", "ollama")
    return {
        "llm_enabled": True,
        "llm_provider": "openai_compatible",
        "llm_base_url": BASE_URL,
        "llm_model": MODEL,
        "llm_api_key_env": "OLLAMA_TEST_KEY",
        "llm_timeout_sec": 180,
        "llm_temperature": 0.1,
        "llm_max_tokens": 1200,
        "llm_fallback_to_rules": True,
        "llm_confidence_max": 0.95,
    }


async def test_real_llm_health_and_structured_nodes(real_config: dict):
    client = build_llm_client(real_config)
    health = client.health()
    assert health["provider"] == "openai_compatible"
    assert health["available"] is True
    assert health["model"] == MODEL

    # NLU：真实模型解析自然语言
    task = await parse_task(client, "MAT-001 为什么不能排产，怎么处理？", "S-001")
    assert task.material_id == "MAT-001"
    assert task.parse_source == "llm"

    # 结构化节点：真实模型输出必须能通过 Pydantic 校验
    payload = {
        "material_id": "MAT-001",
        "trace_id": "T-20261126-0001",
        "status": "completed",
        "conflicts": [],
        "selected_rec": "R-001",
        "final_action_result": {"ok": True, "new_physical_available": 40},
    }
    result, mode = await call_llm_checked(client, "reflect", payload, ReflectOutput, payload["trace_id"])
    assert mode == "llm"
    assert result is not None
    assert result.summary.strip()
