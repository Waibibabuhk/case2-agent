"""LM Studio 接入与推理模型输出解析的离线测试（不联网）。

覆盖：
- `extract_json_object`：纯 JSON / ```json 代码块 / `...` 思考前缀 / 夹带解释文字；
- `LMStudioClient`：默认地址、api key 占位、不发送 response_format；
- 用 httpx.MockTransport 模拟 R1-14B 的真实返回（thinking + fenced JSON），验证 invoke 能解析。
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.agent.llm_client import (
    LMStudioClient,
    build_llm_client,
    extract_json_object,
    normalize_llm_output,
)


# --------------------------------------------------------------------------- #
# extract_json_object
# --------------------------------------------------------------------------- #


def test_extract_plain_json():
    assert extract_json_object('{"summary": "ok"}') == {"summary": "ok"}


def test_extract_fenced_json():
    content = '```json\n{"summary": "代码块里的 JSON"}\n```'
    assert extract_json_object(content) == {"summary": "代码块里的 JSON"}


def test_extract_think_prefix():
    content = '<think>\n用户要求总结。\n</think>\n```json\n{"summary": "思考后的 JSON"}\n```'
    assert extract_json_object(content) == {"summary": "思考后的 JSON"}


def test_extract_with_leading_explanation():
    content = '好的，结果如下：\n{"candidates": [{"action_type": "expedite_wip"}]}\n以上。'
    parsed = extract_json_object(content)
    assert parsed["candidates"][0]["action_type"] == "expedite_wip"


def test_extract_invalid_raises():
    with pytest.raises(ValueError):
        extract_json_object("抱歉，我无法完成这个请求。")
    with pytest.raises(ValueError):
        extract_json_object("[1, 2, 3]")  # JSON 数组不是对象


# --------------------------------------------------------------------------- #
# LMStudioClient 配置
# --------------------------------------------------------------------------- #


def test_build_lmstudio_client_defaults():
    client = build_llm_client(
        {
            "llm_enabled": True,
            "llm_provider": "lmstudio",
            "llm_model": "r1-14b",
            "llm_base_url": None,
            "llm_api_key_env": "LMSTUDIO_TEST_KEY",
            "llm_timeout_sec": 600,
            "llm_max_tokens": 4000,
        }
    )
    assert isinstance(client, LMStudioClient)
    assert client.base_url == "http://127.0.0.1:1234/v1"
    assert client.api_key() == "lm-studio"  # 未配置 key 时的占位值
    assert client.health()["available"] is True
    body = client.build_request_body("reflect", {"material_id": "MAT-001"})
    assert "response_format" not in body  # LM Studio 不接受 json_object
    assert body["model"] == "r1-14b"


async def test_lmstudio_invoke_parses_r1_thinking_output():
    """模拟 R1-14B 的真实返回：`...` + ```json```。"""

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert "response_format" not in payload
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                "<think>先分析数据，再给出 JSON。</think>\n"
                                '```json\n{"summary": "WMS 实物为 0，需要调拨补货"}\n```'
                            ),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            },
        )

    client = LMStudioClient(
        {
            "llm_enabled": True,
            "llm_provider": "lmstudio",
            "llm_model": "r1-14b",
            "llm_base_url": "http://127.0.0.1:1234/v1",
            "llm_api_key_env": "LMSTUDIO_TEST_KEY",
            "llm_timeout_sec": 600,
            "llm_max_tokens": 4000,
            "llm_temperature": 0.1,
        },
        transport=httpx.MockTransport(handler),
    )
    result = await client.invoke("reflect", {"material_id": "MAT-001"})
    assert result == {"summary": "WMS 实物为 0，需要调拨补货"}


# --------------------------------------------------------------------------- #
# 输出结构归一化（真实模型常见：单条假设/裸列表/缺外层键）
# --------------------------------------------------------------------------- #


def test_normalize_bare_hypothesis_object():
    raw = {
        "hypothesis_id": "H-001",
        "conflict_id": "C-x",
        "root_cause": "测试",
        "causal_chain": [],
        "confidence": 0.6,
        "source": "llm",
    }
    assert normalize_llm_output("hypothesize_conflicts", raw) == {"hypotheses": [raw]}


def test_normalize_bare_list_and_already_wrapped():
    candidate = {"action_type": "expedite_wip", "args": {"material_id": "MAT-001"}}
    assert normalize_llm_output("propose_recommendations", [candidate]) == {"candidates": [candidate]}
    wrapped = {"candidates": [candidate]}
    assert normalize_llm_output("propose_recommendations", wrapped) is wrapped
    assert normalize_llm_output("reflect", {"summary": "ok"}) == {"summary": "ok"}
