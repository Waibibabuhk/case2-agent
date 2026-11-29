"""LLM 客户端层单测：mock 模板、真实 provider 协议、call_llm_checked 护栏与审计。

全部离线：真实 provider 用 `httpx.MockTransport` 拦截，不发起任何网络请求；
审计用内存 recorder 替换 `app.gateway.audit.audit_llm`，避免依赖 SQLite。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict

import app.agent.llm_client as llm_client_module
from app.agent.llm_client import (
    CONTROL_FIELDS,
    DisabledLLMClient,
    LLMClient,
    LocalClient,
    MockLLMClient,
    OpenAICompatibleClient,
    QwenClient,
    build_llm_client,
    call_llm_checked,
)
from app.config import CONFIG
from app.models.domain import ConflictHypothesis, RecommendationCandidate
from app.models.tools import ACTION_TYPES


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
    """替换审计对象，保证单测不写数据库。"""
    recorder = AuditRecorder()
    monkeypatch.setattr(llm_client_module, "audit_llm", recorder)
    return recorder


class ScriptedClient(LLMClient):
    """按脚本返回固定 dict 或抛指定异常的假客户端。"""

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


class ValueOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: int


class LooseOutput(BaseModel):
    model_config = ConfigDict(extra="allow")


class CandidateList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidates: list[RecommendationCandidate]


class HypothesisList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hypotheses: list[ConflictHypothesis]


class SummaryOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str


class AnswerOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    evidence_refs: list[str]


def config_with(**overrides: Any) -> dict[str, Any]:
    """在全局 CONFIG 基础上构造测试配置。"""
    cfg = dict(CONFIG)
    cfg.update(overrides)
    return cfg


def load_raw_mock_llm() -> dict[str, Any]:
    """读取 mock_llm.json 原始内容（用于结构对照）。"""
    return json.loads((Path(CONFIG["mock_dir"]) / "mock_llm.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# MockLLMClient
# --------------------------------------------------------------------------- #


async def test_mock_json_covers_six_nodes_and_each_has_default() -> None:
    data = load_raw_mock_llm()
    assert set(data) == {
        "parse_task",
        "plan_observation",
        "hypothesize_conflicts",
        "propose_recommendations",
        "reflect",
        "answer_question",
    }
    for node, templates in data.items():
        assert "default" in templates, f"{node} 缺少 default 模板"


async def test_mock_replaces_template_variables_recursively() -> None:
    client = MockLLMClient()
    trace_id = "T-20261120-0001"

    plan = await client.invoke("plan_observation", {"material_id": "MAT-001", "trace_id": trace_id})
    assert [step["args"]["material_id"] for step in plan["steps"]] == ["MAT-001"] * 4
    assert "{{" not in json.dumps(plan, ensure_ascii=False)

    # 未命中物料走 default，模板里的 material_id/trace_id 仍被替换。
    summary = await client.invoke("reflect", {"material_id": "MAT-002", "trace_id": trace_id})
    assert "MAT-002" in summary["summary"]
    assert trace_id in summary["summary"]
    assert "{{" not in summary["summary"]

    answer = await client.invoke("answer_question", {"material_id": "MAT-003", "trace_id": trace_id})
    assert "MAT-003" in answer["answer"]
    assert trace_id in answer["answer"]


async def test_mock_hit_material_template() -> None:
    client = MockLLMClient()
    result = await client.invoke("propose_recommendations", {"material_id": "MAT-001"})
    candidates = result["candidates"]
    assert len(candidates) == 4
    assert candidates[0]["args"] == {
        "from_warehouse": "WH-B",
        "to_warehouse": "WH-A",
        "material_id": "MAT-001",
        "qty": 40,
    }


async def test_mock_unknown_material_returns_default_template() -> None:
    client = MockLLMClient()
    hit = await client.invoke("propose_recommendations", {"material_id": "MAT-999"})
    fallback = await client.invoke("propose_recommendations", {"material_id": "MAT-001"})
    assert hit != fallback
    assert [c["action_type"] for c in hit["candidates"]] == ["check_wms_receiving", "check_wms_quality"]
    assert hit["candidates"][0]["args"]["material_id"] == "MAT-999"


async def test_mock_missing_node_raises_key_error() -> None:
    client = MockLLMClient()
    with pytest.raises(KeyError):
        await client.invoke("summarize_everything", {"material_id": "MAT-001"})


async def test_mock_returns_deep_copy_per_call() -> None:
    client = MockLLMClient()
    first = await client.invoke("plan_observation", {"material_id": "MAT-001"})
    first["steps"][0]["args"]["material_id"] = "MUTATED"
    second = await client.invoke("plan_observation", {"material_id": "MAT-001"})
    assert second["steps"][0]["args"]["material_id"] == "MAT-001"


async def test_mock_health_contains_required_keys() -> None:
    health = MockLLMClient().health()
    assert set(health) == {"provider", "model", "available", "llm_enabled", "fallback_enabled"}
    assert health["provider"] == "mock"
    assert health["available"] is True
    assert health["llm_enabled"] is True
    assert health["fallback_enabled"] is True


async def test_mock_mat001_outputs_match_spec_trace(fake_llm_audit: AuditRecorder) -> None:
    """MAT-001 的 mock 输出与说明书 §13 示例结构一致，且能通过领域模型校验。"""
    trace_id = "T-20261120-0001"
    client = MockLLMClient()

    # 观察计划：四系统四步
    plan = await client.invoke("plan_observation", {"material_id": "MAT-001"})
    assert [step["tool"] for step in plan["steps"]] == [
        "erp.get_kit_status",
        "wms.get_physical_stock",
        "mes.get_wip_status",
        "srm.get_lead_time",
    ]
    assert all(step["reason"] for step in plan["steps"])

    # 归因：H-001 / H-002，conflict_id 必须是 C-<conflict_type>-MAT-001
    parsed_hypotheses, mode = await call_llm_checked(
        client,
        "hypothesize_conflicts",
        {"material_id": "MAT-001", "trace_id": trace_id},
        HypothesisList,
        trace_id,
    )
    assert mode == "llm"
    assert parsed_hypotheses is not None
    assert [h.hypothesis_id for h in parsed_hypotheses.hypotheses] == ["H-001", "H-002"]
    for hypothesis in parsed_hypotheses.hypotheses:
        assert hypothesis.conflict_id.startswith("C-")
        assert hypothesis.conflict_id.endswith("-MAT-001")
        assert 0.0 <= hypothesis.confidence <= 1.0

    # 建议候选：3 条主处置 + 1 条只读辅助核查，全部通过 RecommendationCandidate
    parsed_candidates, mode = await call_llm_checked(
        client,
        "propose_recommendations",
        {"material_id": "MAT-001", "trace_id": trace_id},
        CandidateList,
        trace_id,
    )
    assert mode == "llm"
    assert parsed_candidates is not None
    candidates = parsed_candidates.candidates
    assert [c.action_type for c in candidates] == [
        "cross_warehouse_transfer",
        "escalate_supplier",
        "delay_schedule",
        "check_wms_receiving",
    ]
    assert candidates[0].args["qty"] == 40
    assert candidates[0].confidence_raw == pytest.approx(0.82)
    assert candidates[1].args["po_id"] == "PO-2001"
    assert candidates[2].args["order_id"] == "SO-1001"
    for candidate in candidates:
        assert candidate.action_type in ACTION_TYPES
        assert candidate.description and candidate.impact_scope
        assert candidate.reasoning and candidate.expected_effect
        assert 0.0 <= candidate.confidence_raw <= 1.0
    assert ACTION_TYPES[candidates[3].action_type].read_only is True

    # 复盘 / 追问
    parsed_summary, mode = await call_llm_checked(
        client, "reflect", {"material_id": "MAT-001", "trace_id": trace_id}, SummaryOutput, trace_id
    )
    assert mode == "llm"
    assert parsed_summary is not None
    assert "大模型归因 2 条" in parsed_summary.summary

    parsed_answer, mode = await call_llm_checked(
        client, "answer_question", {"material_id": "MAT-001", "trace_id": trace_id}, AnswerOutput, trace_id
    )
    assert mode == "llm"
    assert parsed_answer is not None
    assert "计划齐套" in parsed_answer.answer
    assert parsed_answer.evidence_refs
    assert fake_llm_audit.failures == []


# --------------------------------------------------------------------------- #
# 工厂 / 禁用
# --------------------------------------------------------------------------- #


def test_build_llm_client_defaults_to_mock() -> None:
    client = build_llm_client(config_with(llm_provider="mock"))
    assert isinstance(client, MockLLMClient)
    assert client.provider == "mock"


@pytest.mark.parametrize(
    ("provider", "expected_type", "expected_name"),
    [
        ("openai_compatible", OpenAICompatibleClient, "openai_compatible"),
        ("openai", OpenAICompatibleClient, "openai_compatible"),
        ("qwen", QwenClient, "qwen"),
        ("local", LocalClient, "local"),
    ],
)
def test_build_llm_client_real_providers(provider: str, expected_type: type, expected_name: str) -> None:
    client = build_llm_client(config_with(llm_provider=provider, llm_base_url="http://llm.local/v1"))
    assert isinstance(client, expected_type)
    assert client.provider == expected_name
    assert client.health()["provider"] == expected_name


def test_build_llm_client_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError):
        build_llm_client(config_with(llm_provider="some_new_provider"))


async def test_disabled_client_health_and_invoke() -> None:
    client = build_llm_client(config_with(llm_enabled=False))
    assert isinstance(client, DisabledLLMClient)
    assert client.provider == "disabled"
    health = client.health()
    assert health["available"] is False
    assert health["llm_enabled"] is False
    with pytest.raises(RuntimeError):
        await client.invoke("parse_task", {"material_id": "MAT-001"})


# --------------------------------------------------------------------------- #
# call_llm_checked
# --------------------------------------------------------------------------- #


async def test_call_llm_checked_success_returns_model_and_audits(fake_llm_audit: AuditRecorder) -> None:
    client = ScriptedClient({"value": 7})
    payload = {"material_id": "MAT-001", "trace_id": "T-1"}
    parsed, mode = await call_llm_checked(client, "some_node", payload, ValueOutput, "T-1")

    assert isinstance(parsed, ValueOutput)
    assert parsed.value == 7
    assert mode == "llm"
    assert client.calls == [("some_node", payload)]
    assert fake_llm_audit.failures == []
    assert len(fake_llm_audit.successes) == 1
    record = fake_llm_audit.successes[0]
    assert record["trace_id"] == "T-1"
    assert record["node"] == "some_node"
    assert record["provider"] == "scripted"
    assert record["model"] == "scripted-v1"
    assert record["payload"] == payload
    assert record["output"] == {"value": 7}
    assert isinstance(record["latency_ms"], int)
    assert record["latency_ms"] >= 0


async def test_call_llm_checked_validation_error_falls_back(fake_llm_audit: AuditRecorder) -> None:
    client = ScriptedClient({"value": "not-an-int"})
    parsed, mode = await call_llm_checked(client, "some_node", {}, ValueOutput, "T-2")

    assert parsed is None
    assert mode == "rule_fallback"
    assert len(fake_llm_audit.failures) == 1
    assert fake_llm_audit.failures[0]["node"] == "some_node"
    assert isinstance(fake_llm_audit.failures[0]["error"], Exception)


async def test_call_llm_checked_timeout_falls_back(fake_llm_audit: AuditRecorder) -> None:
    client = ScriptedClient(error=httpx.TimeoutException("timeout"))
    parsed, mode = await call_llm_checked(client, "some_node", {}, ValueOutput, "T-3")

    assert (parsed, mode) == (None, "rule_fallback")
    assert len(fake_llm_audit.failures) == 1


async def test_call_llm_checked_non_dict_output_falls_back(fake_llm_audit: AuditRecorder) -> None:
    client = ScriptedClient(["not", "a", "dict"])
    parsed, mode = await call_llm_checked(client, "some_node", {}, ValueOutput, "T-4")
    assert (parsed, mode) == (None, "rule_fallback")


@pytest.mark.parametrize("field", sorted(CONTROL_FIELDS))
async def test_call_llm_checked_rejects_control_fields(field: str, fake_llm_audit: AuditRecorder) -> None:
    client = ScriptedClient({field: "evil"})
    parsed, mode = await call_llm_checked(client, "some_node", {}, LooseOutput, "T-5")

    assert (parsed, mode) == (None, "rule_fallback")
    assert len(fake_llm_audit.failures) == 1
    assert field in str(fake_llm_audit.failures[0]["error"])


async def test_call_llm_checked_rejects_nested_control_fields(fake_llm_audit: AuditRecorder) -> None:
    client = ScriptedClient({"candidates": [{"action_type": "x", "status": "completed"}]})
    parsed, mode = await call_llm_checked(client, "some_node", {}, LooseOutput, "T-6")
    assert (parsed, mode) == (None, "rule_fallback")
    assert fake_llm_audit.failures


async def test_call_llm_checked_reraises_when_fallback_disabled(
    monkeypatch: pytest.MonkeyPatch, fake_llm_audit: AuditRecorder
) -> None:
    monkeypatch.setitem(CONFIG, "llm_fallback_to_rules", False)
    client = ScriptedClient(error=ValueError("boom"))

    with pytest.raises(ValueError, match="boom"):
        await call_llm_checked(client, "some_node", {}, ValueOutput, "T-7")
    assert len(fake_llm_audit.failures) == 1


async def test_call_llm_checked_uses_health_identity_when_attrs_missing(fake_llm_audit: AuditRecorder) -> None:
    class HealthIdentityClient(LLMClient):
        def __init__(self) -> None:
            self.provider = ""
            self.model = ""

        async def invoke(self, node: str, payload: dict[str, Any]) -> dict[str, Any]:
            return {"value": 1}

        def health(self) -> dict[str, Any]:
            return {
                "provider": "qwen",
                "model": "qwen-max",
                "available": True,
                "llm_enabled": True,
                "fallback_enabled": True,
            }

    parsed, mode = await call_llm_checked(HealthIdentityClient(), "some_node", {}, ValueOutput, "T-8")
    assert (parsed is not None, mode) == (True, "llm")
    record = fake_llm_audit.successes[0]
    assert record["provider"] == "qwen"
    assert record["model"] == "qwen-max"


# --------------------------------------------------------------------------- #
# 真实 provider：httpx.MockTransport（离线）
# --------------------------------------------------------------------------- #


def _http_config(**overrides: Any) -> dict[str, Any]:
    base = config_with(
        llm_provider="openai_compatible",
        llm_base_url="http://llm.local/v1",
        llm_model="gpt-4o-mini",
        llm_timeout_sec=5,
    )
    base.update(overrides)
    return base


async def test_openai_compatible_invoke_request_and_parse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"material_id": "MAT-001"})}}]},
        )

    client = OpenAICompatibleClient(_http_config(), transport=httpx.MockTransport(handler))
    assert client.health()["available"] is True

    result = await client.invoke("parse_task", {"material_id": "MAT-001"})
    assert result == {"material_id": "MAT-001"}
    assert captured["url"] == "http://llm.local/v1/chat/completions"
    assert captured["headers"]["authorization"] == "Bearer sk-test"

    body = captured["body"]
    assert body["model"] == "gpt-4o-mini"
    assert body["temperature"] == pytest.approx(0.1)
    assert body["max_tokens"] == 1200
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"][0]["role"] == "system"
    assert "parse_task" in body["messages"][1]["content"]
    assert "MAT-001" in body["messages"][1]["content"]


def test_http_client_health_when_config_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    no_key = OpenAICompatibleClient(_http_config())
    assert no_key.health()["available"] is False

    no_base_url = OpenAICompatibleClient(_http_config(llm_base_url=None))
    assert no_base_url.health()["available"] is False

    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    assert OpenAICompatibleClient(_http_config()).health()["available"] is True


async def test_http_client_invoke_without_base_url_or_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    with pytest.raises(RuntimeError):
        await OpenAICompatibleClient(_http_config(llm_base_url=None)).invoke("x", {})

    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        await OpenAICompatibleClient(_http_config()).invoke("x", {})


async def test_http_client_http_error_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "upstream boom"})

    client = OpenAICompatibleClient(_http_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPStatusError):
        await client.invoke("reflect", {"material_id": "MAT-001"})


@pytest.mark.parametrize("content", ["not-json", "[1, 2, 3]"])
async def test_http_client_invalid_content_raises_value_error(
    content: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client = OpenAICompatibleClient(_http_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(ValueError):
        await client.invoke("reflect", {"material_id": "MAT-001"})


async def test_call_llm_checked_http_error_falls_back(
    monkeypatch: pytest.MonkeyPatch, fake_llm_audit: AuditRecorder
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "unavailable"})

    client = OpenAICompatibleClient(_http_config(), transport=httpx.MockTransport(handler))
    parsed, mode = await call_llm_checked(client, "reflect", {"material_id": "MAT-001"}, ValueOutput, "T-9")

    assert (parsed, mode) == (None, "rule_fallback")
    assert fake_llm_audit.failures
    assert fake_llm_audit.failures[0]["provider"] == "openai_compatible"
    assert fake_llm_audit.failures[0]["model"] == "gpt-4o-mini"
