"""AgentState 与 JSON 的相互转换（checkpoint 持久化 / 审计 trace 共用）。

state 里既有 Pydantic 模型也有 datetime，直接 json.dumps 会失败；
这里统一走 `model_dump(mode="json")` 与 Pydantic 反序列化。
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from app.models.agent_state import AgentState
from app.models.domain import (
    Conflict,
    ConflictHypothesis,
    MaterialState,
    Recommendation,
    TaskSpec,
)

_MODEL_FIELDS: dict[str, type[BaseModel]] = {
    "conflicts": Conflict,
    "conflict_hypotheses": ConflictHypothesis,
    "recommendations": Recommendation,
    "auxiliary_recommendations": Recommendation,
}


def to_jsonable(value: Any) -> Any:
    """把任意模型/时间转成可 json 序列化结构。"""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def state_to_json(state: AgentState) -> str:
    return json.dumps(to_jsonable(dict(state)), ensure_ascii=False)


def compact_states(states: dict[str, MaterialState]) -> dict[str, Any]:
    """给 LLM 用的紧凑四系统状态：只保留判断需要的字段，去掉 raw/extra，降低提示词体积。

    真实本地模型（尤其 14B 推理模型）提示词越长越慢，且容易被无关字段干扰。
    """
    return {
        system: {
            "system": state.system,
            "as_of": state.as_of.isoformat(),
            "source_status": state.source_status.value,
            "payload": state.payload,
        }
        for system, state in states.items()
    }


def state_from_json(text: str) -> AgentState:
    raw = json.loads(text)
    return normalize_state(raw)


def normalize_state(raw: dict[str, Any]) -> AgentState:
    """把 dict 还原成带领域模型对象的 AgentState。"""
    data = dict(raw)

    # 四系统状态
    states_raw = data.get("states") or {}
    data["states"] = {
        system: MaterialState.model_validate(value) for system, value in states_raw.items()
    }

    # 模型列表
    for field, model in _MODEL_FIELDS.items():
        items = data.get(field)
        if items:
            data[field] = [model.model_validate(item) for item in items]

    if data.get("task_spec"):
        data["task_spec"] = TaskSpec.model_validate(data["task_spec"])

    if data.get("last_updated_at") and isinstance(data["last_updated_at"], str):
        data["last_updated_at"] = datetime.fromisoformat(data["last_updated_at"])

    return data  # type: ignore[return-value]
