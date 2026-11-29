"""领域模型契约（说明书 §6.1 / §10.1）。

本文件只放“跨层共享”的 Pydantic 契约；工具 schema 在 `models/tools.py`，
Agent 状态在 `models/agent_state.py`，主数据在 `models/master_data.py`。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Shared Pydantic contracts for states, conflicts, recommendations,
# - task specs, approval requests and case memory.
# --------------------------------------------------------------------------- #

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# --------------------------------------------------------------------------- #
# 基础枚举
# --------------------------------------------------------------------------- #


class SourceStatus(str, Enum):
    FRESH = "fresh"
    STALE = "stale"
    MISSING = "missing"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


SEVERITY_ORDER: dict[str, int] = {
    Severity.LOW.value: 0,
    Severity.MEDIUM.value: 1,
    Severity.HIGH.value: 2,
}

CONFLICT_TYPES: tuple[str, ...] = (
    "planned_vs_physical",
    "wip_not_ready",
    "supplier_delay_unreflected",
    "sync_lag",
    "reservation_mismatch",
    "quality_or_batch_blocked",
)

# 面向用户的中文名称（API/复盘/追问等用户可见文本使用，避免页面出现英文枚举值）
CONFLICT_TYPE_ZH: dict[str, str] = {
    "planned_vs_physical": "计划齐套 vs 实物无货",
    "wip_not_ready": "在制未完工",
    "supplier_delay_unreflected": "供应商延迟未同步",
    "sync_lag": "系统同步延迟",
    "reservation_mismatch": "预留口径不一致",
    "quality_or_batch_blocked": "质检冻结/批次不合格",
}

SEVERITY_ZH: dict[str, str] = {"low": "低", "medium": "中", "high": "高"}


class TaskIntent(str, Enum):
    DIAGNOSE = "diagnose"
    RESOLVE = "resolve"
    EXPLAIN = "explain"
    APPROVE = "approve"


AgentStatus = Literal[
    "running",
    "waiting_selection",
    "waiting_approval",
    "executing",
    "completed",
    "rejected",
    "escalated",
    "failed",
]

ApprovalStatus = Literal["pending", "approved", "rejected", "cancelled", "escalated"]

ExecutionState = Literal["idle", "in_progress", "used", "failed"]

ValidationStatus = Literal["valid", "fallback", "discarded"]

RecSource = Literal["llm", "rule"]


# --------------------------------------------------------------------------- #
# 状态与冲突
# --------------------------------------------------------------------------- #


class MaterialState(BaseModel):
    """单个系统对某个物料的当前状态。

    `payload` 为已解析的业务字段（相对时间已解析为 UTC），且**不包含 as_of**；
    `as_of` 唯一权威在 `MaterialState.as_of`。
    """

    model_config = ConfigDict(extra="forbid")

    material_id: str
    system: str
    as_of: datetime
    source_status: SourceStatus
    payload: dict[str, Any] = Field(default_factory=dict)
    raw: dict[str, Any] = Field(default_factory=dict)

    @field_validator("payload")
    @classmethod
    def _payload_must_not_contain_as_of(cls, value: dict[str, Any]) -> dict[str, Any]:
        if "as_of" in value:
            raise ValueError("payload 不得包含 as_of；as_of 以 MaterialState.as_of 为唯一权威")
        return value

    @property
    def is_usable(self) -> bool:
        return self.source_status in (SourceStatus.FRESH, SourceStatus.STALE)


class Conflict(BaseModel):
    """主冲突：唯一由规则事实层生成，LLM 不得新增。"""

    model_config = ConfigDict(extra="forbid")

    conflict_id: str
    material_id: str
    conflict_type: str
    severity: Severity
    description: str
    evidence: list[MaterialState]
    data_quality_warning: bool = False
    earliest_available_time: datetime | None = None

    @field_validator("conflict_type")
    @classmethod
    def _conflict_type_whitelisted(cls, value: str) -> str:
        if value not in CONFLICT_TYPES:
            raise ValueError(f"未知 conflict_type: {value}")
        return value


class ConflictHypothesis(BaseModel):
    """LLM 根因假设：仅展示，不参与 severity / 审批决策。"""

    model_config = ConfigDict(extra="forbid")

    hypothesis_id: str
    conflict_id: str
    root_cause: str
    causal_chain: list[str]
    missing_evidence: list[str] = Field(default_factory=list)
    suggested_queries: list[dict] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source: Literal["llm", "rule"] = "llm"


# --------------------------------------------------------------------------- #
# 任务与建议
# --------------------------------------------------------------------------- #


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    material_id: str | None = None
    intent: TaskIntent = TaskIntent.DIAGNOSE
    focus_systems: list[str] = Field(default_factory=list)
    time_range: str | None = None
    question: str | None = None
    raw_message: str | None = None
    parse_source: Literal["llm", "rule", "api"] = "api"


class RecommendationCandidate(BaseModel):
    """LLM 原始候选（未经校验），只用于 recommend 节点内部。"""

    model_config = ConfigDict(extra="forbid")

    action_type: str
    args: dict[str, Any] = Field(default_factory=dict)
    description: str
    impact_scope: str
    evidence_refs: list[str] = Field(default_factory=list)
    reasoning: str
    expected_effect: str
    confidence_raw: float


class Recommendation(BaseModel):
    """对外主/辅建议：带 tool_name/tool_args/read_only，可直接驱动审批与执行。"""

    model_config = ConfigDict(extra="forbid")

    rec_id: str
    action_type: str
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    read_only: bool = False
    description: str
    impact_scope: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_refs: list[str] = Field(default_factory=list)
    risk_level: str
    requires_approval: bool
    source: RecSource = "rule"
    reasoning: str | None = None
    expected_effect: str | None = None
    llm_confidence_raw: float | None = None
    validation_status: ValidationStatus = "valid"


class CaseMemory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    material_id: str
    conflict_types: list[str]
    selected_action: str | None = None
    outcome: Literal["completed", "rejected", "escalated", "failed"]
    summary: str
    embedding: list[float] | None = None
    created_at: datetime


# --------------------------------------------------------------------------- #
# 审批
# --------------------------------------------------------------------------- #


class ApprovalRequest(BaseModel):
    """写操作审批请求（说明书 §10.1）。

    `args` 与 `Recommendation.tool_args`、`execute_tool` 入参三者必须 args_hash 一致。
    """

    model_config = ConfigDict(extra="forbid")

    request_id: str
    trace_id: str
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    args_hash: str
    evidence: list[dict] = Field(default_factory=list)
    recommendation: Recommendation
    llm_reasoning: str | None = None
    status: ApprovalStatus = "pending"
    execution_state: ExecutionState = "idle"
    retry_count: int = 0
    idempotency_key: str | None = None
    approver: str | None = None
    reason: str | None = None
    created_at: datetime
    expires_at: datetime
