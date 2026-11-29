r"""真实 LM Studio 本地模型可选测试（默认跳过）。

前提：LM Studio 已启动本地服务（1234），且已加载模型（默认 r1-14b）。

启用：
    $env:CASE2_TEST_LMSTUDIO='1'
    .\.venv\Scripts\python.exe -m pytest tests\test_lmstudio_optional.py -q

注意：R1-14B 为推理型模型，本机 8GB 显存下单次回答可能需要 1~4 分钟。
"""

from __future__ import annotations

import os

import pytest

from app.agent.llm_client import build_llm_client, call_llm_checked
from app.agent.validators import AnswerOutput
from app.db import reset_db

_ENABLED = os.environ.get("CASE2_TEST_LMSTUDIO", "").strip().lower() in {"1", "true", "yes", "on"}
BASE_URL = os.environ.get("CASE2_TEST_LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1")
MODEL = os.environ.get("CASE2_TEST_LMSTUDIO_MODEL", "r1-14b")

pytestmark = pytest.mark.skipif(
    not _ENABLED,
    reason="未启用 LM Studio 真实模型测试（设置 CASE2_TEST_LMSTUDIO=1，并确保 LM Studio 本地服务已启动）",
)


@pytest.fixture()
def lmstudio_config() -> dict:
    reset_db()
    return {
        "llm_enabled": True,
        "llm_provider": "lmstudio",
        "llm_base_url": BASE_URL,
        "llm_model": MODEL,
        "llm_timeout_sec": 900,
        "llm_temperature": 0.1,
        "llm_max_tokens": 4000,
        "llm_fallback_to_rules": True,
    }


async def test_lmstudio_answer_question(lmstudio_config: dict):
    client = build_llm_client(lmstudio_config)
    health = client.health()
    assert health["provider"] == "lmstudio"
    assert health["available"] is True

    payload = {
        "trace_id": "T-20261129-0001",
        "question": "为什么计划齐套 vs 实物无货是高风险？",
        "material_id": "MAT-001",
        "conflicts": [
            {
                "conflict_id": "C-planned_vs_physical-MAT-001",
                "conflict_type": "planned_vs_physical",
                "severity": "high",
                "description": "ERP 判齐套，WMS 实物可拣为 0",
            }
        ],
    }
    result, mode = await call_llm_checked(client, "answer_question", payload, AnswerOutput, "T-20261129-0001")
    assert mode == "llm"
    assert result is not None
    assert result.answer.strip()
