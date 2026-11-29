"""NLU 单测：LLM 正常解析、Pydantic 校验、规则 fallback（正则 + 关键词）。

全部离线：LLM 用脚本假客户端或 `MockLLMClient`，审计用内存 recorder。
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

import app.agent.llm_client as llm_client_module
from app.agent.llm_client import DisabledLLMClient, LLMClient, MockLLMClient
from app.agent.nlu import (
    extract_intent,
    extract_material_id,
    parse_task,
    parse_task_by_rules,
)
from app.config import CONFIG
from app.models.domain import TaskIntent


# --------------------------------------------------------------------------- #
# 测试替身
# --------------------------------------------------------------------------- #


class AuditRecorder:
    """记录 audit_llm.success/fail 入参的内存替身。"""

    def __init__(self) -> None:
        self.successes: list[dict[str, Any]] = []
        self.failures: list[dict[str, Any]] = []

    def success(self, **kwargs: Any) -> str:
        self.successes.append(kwargs)
        return "llm-audit-ok"

    def fail(self, **kwargs: Any) -> str:
        self.failures.append(kwargs)
        return "llm-audit-fail"


@pytest.fixture(autouse=True)
def fake_llm_audit(monkeypatch: pytest.MonkeyPatch) -> AuditRecorder:
    recorder = AuditRecorder()
    monkeypatch.setattr(llm_client_module, "audit_llm", recorder)
    return recorder


class ScriptedClient(LLMClient):
    """返回固定 NLU 输出或抛指定异常的假客户端。"""

    provider = "scripted"
    model = "scripted-v1"

    def __init__(self, response: Any = None, error: BaseException | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def invoke(self, node: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((node, payload))
        if self.error is not None:
            raise self.error
        return copy.deepcopy(self.response)

    def health(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "available": True,
            "llm_enabled": True,
            "fallback_enabled": True,
        }


class BrokenClient(ScriptedClient):
    """恒失败的客户端（模拟 LLM 不可用 / 超时）。"""

    def __init__(self) -> None:
        super().__init__(error=RuntimeError("llm unavailable"))


def _llm_payload(**overrides: Any) -> dict[str, Any]:
    payload = {
        "material_id": "MAT-001",
        "intent": "explain",
        "focus_systems": ["ERP", "WMS"],
        "time_range": "now+7d",
        "question": "为什么 ERP 齐套但 WMS 实物为 0",
    }
    payload.update(overrides)
    return payload


# --------------------------------------------------------------------------- #
# 纯规则函数
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("解释一下 MAT-001 为什么对不上", TaskIntent.EXPLAIN),
        ("MAT-001 原因是什么", TaskIntent.EXPLAIN),
        ("审批 MAT-001 的调拨单", TaskIntent.APPROVE),
        ("这个方案能通过吗 MAT-001", TaskIntent.APPROVE),
        ("MAT-001 怎么处理", TaskIntent.RESOLVE),
        ("解决 MAT-001 缺料", TaskIntent.RESOLVE),
        ("MAT-001 状态排查", TaskIntent.DIAGNOSE),
        ("", TaskIntent.DIAGNOSE),
    ],
)
def test_extract_intent_keywords(message: str, expected: TaskIntent) -> None:
    assert extract_intent(message) is expected


def test_extract_intent_priority_explain_first() -> None:
    # 同时含 EXPLAIN 与 APPROVE 关键词时，按优先级 EXPLAIN 胜出。
    assert extract_intent("为什么审批被拒绝 MAT-001") is TaskIntent.EXPLAIN


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("MAT-001 齐套吗", "MAT-001"),
        ("mat-003 库存异常", "MAT-003"),
        ("物料 MAT-999 与 MAT-001 对比", "MAT-999"),
        ("库存对不上", None),
        ("", None),
    ],
)
def test_extract_material_id(message: str, expected: str | None) -> None:
    assert extract_material_id(message) == expected


def test_parse_task_by_rules_backfills_fields() -> None:
    spec = parse_task_by_rules("请解释 MAT-002 为什么延迟", "S-RULE")
    assert spec.session_id == "S-RULE"
    assert spec.material_id == "MAT-002"
    assert spec.intent is TaskIntent.EXPLAIN
    assert spec.parse_source == "rule"
    assert spec.raw_message == "请解释 MAT-002 为什么延迟"
    assert spec.question == "请解释 MAT-002 为什么延迟"


# --------------------------------------------------------------------------- #
# LLM 成功路径
# --------------------------------------------------------------------------- #


async def test_parse_task_llm_success(fake_llm_audit: AuditRecorder) -> None:
    client = ScriptedClient(_llm_payload())
    spec = await parse_task(client, "MAT-001 为什么账实不符", "S-001")

    assert spec.session_id == "S-001"
    assert spec.material_id == "MAT-001"
    assert spec.intent is TaskIntent.EXPLAIN
    assert spec.focus_systems == ["ERP", "WMS"]
    assert spec.time_range == "now+7d"
    assert spec.question == "为什么 ERP 齐套但 WMS 实物为 0"
    assert spec.raw_message == "MAT-001 为什么账实不符"
    assert spec.parse_source == "llm"

    assert client.calls and client.calls[0][0] == "parse_task"
    payload = client.calls[0][1]
    assert payload["message"] == "MAT-001 为什么账实不符"
    assert payload["session_id"] == "S-001"
    assert payload["material_id"] == "MAT-001"
    assert fake_llm_audit.successes and fake_llm_audit.successes[0]["node"] == "parse_task"
    assert fake_llm_audit.failures == []


async def test_parse_task_llm_normalizes_material_and_intent() -> None:
    client = ScriptedClient(_llm_payload(material_id="mat-002", intent="DIAGNOSE", question=None))
    spec = await parse_task(client, "mat-002 状态排查", "S-002")

    assert spec.material_id == "MAT-002"
    assert spec.intent is TaskIntent.DIAGNOSE
    assert spec.parse_source == "llm"
    # LLM 未给 question 时回填原始消息
    assert spec.question == "mat-002 状态排查"


async def test_parse_task_llm_empty_material_becomes_none() -> None:
    client = ScriptedClient(_llm_payload(material_id=""))
    spec = await parse_task(client, "库存对不上", "S-003")

    assert spec.material_id is None
    assert spec.parse_source == "llm"
    assert spec.raw_message == "库存对不上"


# --------------------------------------------------------------------------- #
# Fallback 路径
# --------------------------------------------------------------------------- #


async def test_parse_task_falls_back_when_llm_raises(fake_llm_audit: AuditRecorder) -> None:
    spec = await parse_task(BrokenClient(), "请解释 MAT-001 为什么对不上", "S-004")

    assert spec.parse_source == "rule"
    assert spec.material_id == "MAT-001"
    assert spec.intent is TaskIntent.EXPLAIN
    assert spec.session_id == "S-004"
    assert spec.raw_message == "请解释 MAT-001 为什么对不上"
    assert fake_llm_audit.failures


async def test_parse_task_falls_back_when_disabled() -> None:
    spec = await parse_task(DisabledLLMClient(), "审批 MAT-003 的调拨", "S-005")

    assert spec.parse_source == "rule"
    assert spec.material_id == "MAT-003"
    assert spec.intent is TaskIntent.APPROVE


async def test_parse_task_falls_back_on_invalid_output_schema() -> None:
    # intent 非法 → NLUOutput 校验失败 → 规则 fallback
    client = ScriptedClient(_llm_payload(intent="do_something_else"))
    spec = await parse_task(client, "MAT-001 怎么处理", "S-006")
    assert spec.parse_source == "rule"
    assert spec.intent is TaskIntent.RESOLVE


async def test_parse_task_falls_back_on_invalid_material_id() -> None:
    client = ScriptedClient(_llm_payload(material_id="NOT-A-MATERIAL"))
    spec = await parse_task(client, "MAT-001 状态排查", "S-007")
    assert spec.parse_source == "rule"
    assert spec.material_id == "MAT-001"


async def test_parse_task_falls_back_on_control_field(fake_llm_audit: AuditRecorder) -> None:
    client = ScriptedClient(_llm_payload(status="completed"))
    spec = await parse_task(client, "MAT-001 状态排查", "S-008")

    assert spec.parse_source == "rule"
    assert spec.material_id == "MAT-001"
    assert fake_llm_audit.failures


async def test_parse_task_no_material_returns_none() -> None:
    spec = await parse_task(BrokenClient(), "库存对不上怎么办", "S-009")

    assert spec.material_id is None
    assert spec.parse_source == "rule"
    assert spec.session_id == "S-009"
    assert spec.raw_message == "库存对不上怎么办"


async def test_parse_task_reraises_is_contained_even_when_fallback_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # call_llm_checked 在 fallback=False 时会 re-raise，NLU 仍必须返回 TaskSpec。
    monkeypatch.setitem(CONFIG, "llm_fallback_to_rules", False)
    spec = await parse_task(BrokenClient(), "MAT-001 怎么处理", "S-010")
    assert spec.parse_source == "rule"
    assert spec.material_id == "MAT-001"
    assert spec.intent is TaskIntent.RESOLVE


# --------------------------------------------------------------------------- #
# 与 MockLLMClient 的联调（离线演示路径）
# --------------------------------------------------------------------------- #


async def test_parse_task_with_mock_client_mat001(fake_llm_audit: AuditRecorder) -> None:
    spec = await parse_task(MockLLMClient(), "MAT-001 齐套但实物不可拣，帮我排查", "S-101")

    assert spec.parse_source == "llm"
    assert spec.material_id == "MAT-001"
    assert spec.intent is TaskIntent.DIAGNOSE
    assert spec.session_id == "S-101"
    assert spec.raw_message == "MAT-001 齐套但实物不可拣，帮我排查"
    assert spec.focus_systems == ["ERP", "WMS", "MES", "SRM"]
    assert fake_llm_audit.successes[0]["provider"] == "mock"
    assert fake_llm_audit.failures == []


async def test_parse_task_with_mock_client_other_material_uses_default() -> None:
    spec = await parse_task(MockLLMClient(), "MAT-003 状态排查", "S-102")

    assert spec.parse_source == "llm"
    assert spec.material_id == "MAT-003"
    assert spec.intent is TaskIntent.DIAGNOSE


async def test_parse_task_with_mock_client_without_material() -> None:
    spec = await parse_task(MockLLMClient(), "库存对不上", "S-103")

    assert spec.parse_source == "llm"
    assert spec.material_id is None
    assert spec.raw_message == "库存对不上"
