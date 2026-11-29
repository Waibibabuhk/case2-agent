"""LLM 输出校验与置信度校准（说明书 §6.6 / §9.2 / §9.5）。

原则：LLM 负责“想”，这里负责“验”——
- 所有 LLM 结构化输出先过 Pydantic；
- 建议候选再校验 action_type 白名单、args schema、业务 ID、evidence 引用；
- 置信度统一由规则校准并 clamp 到 `llm_confidence_max`。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Validates LLM candidates against schema, business IDs and evidence,
# - and calibrates confidence with deterministic factors.
# --------------------------------------------------------------------------- #

from __future__ import annotations

from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict, Field

from app.agent.args_builder import (
    ArgsBuildError,
    build_args,
    validate_business_ids,
    validate_tool_args,
    values_equal,
)
from app.models.domain import (
    Conflict,
    ConflictHypothesis,
    MaterialState,
    Recommendation,
    RecommendationCandidate,
    SourceStatus,
)
from app.models.master_data import MockMasterData
from app.models.tools import ACTION_TYPES, TOOL_SPECS

READ_ONLY_OBSERVE_TOOLS: set[str] = {name for name, spec in TOOL_SPECS.items() if spec.read_only}


# --------------------------------------------------------------------------- #
# LLM 各节点的输出模型
# --------------------------------------------------------------------------- #


class ObservationStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""


class ObservationPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: list[ObservationStep] = Field(default_factory=list)


class HypothesisList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hypotheses: list[ConflictHypothesis] = Field(default_factory=list)


class RecommendationCandidateList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidates: list[RecommendationCandidate] = Field(default_factory=list)


class ReflectOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str


class AnswerOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    evidence_refs: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# 置信度校准
# --------------------------------------------------------------------------- #


def freshness_factor(states: dict[str, MaterialState]) -> float:
    """1.0=全部新鲜；有 STALE→0.6；有 MISSING 且无 STALE→0.3（说明书 §9.2）。"""
    statuses = [state.source_status for state in states.values() if state is not None]
    if not statuses:
        return 0.3
    if all(status is SourceStatus.FRESH for status in statuses):
        return 1.0
    if any(status is SourceStatus.STALE for status in statuses):
        return 0.6
    return 0.3


def consistency_factor(conflicts: Iterable[Conflict]) -> float:
    return 0.8 if any(conflict.data_quality_warning for conflict in conflicts) else 1.0


def calibrate_confidence(
    raw: float,
    *,
    states: dict[str, MaterialState],
    conflicts: Iterable[Conflict],
    confidence_max: float,
) -> float:
    confidence = raw * freshness_factor(states) * consistency_factor(conflicts)
    return max(0.0, min(confidence, float(confidence_max)))


# --------------------------------------------------------------------------- #
# 观察计划
# --------------------------------------------------------------------------- #


def validate_observation_plan(
    plan: ObservationPlan,
    *,
    material_id: str,
    max_steps: int,
) -> list[dict[str, Any]]:
    """过滤成只读白名单内的可执行步骤，并对 material_id 做约束。"""
    steps: list[dict[str, Any]] = []
    seen: set[str] = set()
    for step in plan.steps:
        if len(steps) >= max_steps:
            break
        if step.tool not in READ_ONLY_OBSERVE_TOOLS or step.tool in seen:
            continue
        args = dict(step.args or {})
        if args.get("material_id") != material_id:
            continue
        steps.append({"tool": step.tool, "args": args, "reason": step.reason})
        seen.add(step.tool)
    return steps


# --------------------------------------------------------------------------- #
# 根因假设
# --------------------------------------------------------------------------- #


def validate_hypotheses(
    hypotheses: Iterable[ConflictHypothesis],
    conflicts: list[Conflict],
) -> list[ConflictHypothesis]:
    """只保留引用真实 conflict_id 的假设，confidence 截断到 [0,1]。

    额外做两件确定性清洗（真实模型常见问题，不影响规则结论）：
    - 同一 conflict 只保留第一条假设（模型可能重复输出）；
    - 假设数量不超过主矛盾数量。
    """
    known = {conflict.conflict_id for conflict in conflicts}
    result: list[ConflictHypothesis] = []
    seen: set[str] = set()
    for index, hypothesis in enumerate(hypotheses, start=1):
        if hypothesis.conflict_id not in known or hypothesis.conflict_id in seen:
            continue
        seen.add(hypothesis.conflict_id)
        data = hypothesis.model_dump()
        data["hypothesis_id"] = f"H-{index:03d}"
        data["confidence"] = max(0.0, min(float(data.get("confidence", 0.0)), 1.0))
        data["source"] = "llm"
        result.append(ConflictHypothesis.model_validate(data))
        if len(result) >= len(conflicts):
            break
    return result


# --------------------------------------------------------------------------- #
# 建议候选
# --------------------------------------------------------------------------- #


def make_recommendation(
    rec_id: str,
    action_type: str,
    args: dict[str, Any],
    *,
    description: str,
    impact_scope: str,
    evidence_refs: list[str],
    confidence: float,
    source: str,
    reasoning: str | None = None,
    expected_effect: str | None = None,
    llm_confidence_raw: float | None = None,
    validation_status: str = "valid",
) -> Recommendation:
    """按 9.4 白名单强制填充 tool_name/read_only/risk/requires_approval。"""
    spec = ACTION_TYPES[action_type]
    return Recommendation(
        rec_id=rec_id,
        action_type=action_type,
        tool_name=spec.tool_name,
        tool_args=args,
        read_only=bool(spec.read_only),
        description=description,
        impact_scope=impact_scope,
        confidence=max(0.0, min(float(confidence), 1.0)),
        evidence_refs=list(evidence_refs),
        risk_level=str(spec.risk_level or "high"),
        requires_approval=bool(spec.requires_approval),
        source=source,  # type: ignore[arg-type]
        reasoning=reasoning,
        expected_effect=expected_effect,
        llm_confidence_raw=llm_confidence_raw,
        validation_status=validation_status,  # type: ignore[arg-type]
    )


def validate_candidate(
    candidate: RecommendationCandidate,
    *,
    material_id: str,
    states: dict[str, MaterialState],
    master: MockMasterData,
    conflicts: list[Conflict],
    confidence_max: float,
    earliest_available_time: Any = None,
) -> tuple[Recommendation | None, str]:
    """校验单个 LLM 候选；返回 (Recommendation|None, 原因/丢弃理由)。"""
    spec = ACTION_TYPES.get(candidate.action_type)
    if spec is None or spec.action_type == "manual_review":
        return None, f"action_type 不在 9.4 白名单: {candidate.action_type}"
    if spec.tool_name is None or spec.read_only is None:
        return None, "action_type 缺少工具映射"

    try:
        rule_args = build_args(
            candidate.action_type,
            material_id=material_id,
            states=states,
            master=master,
            earliest_available_time=earliest_available_time,
        )
    except ArgsBuildError as exc:
        return None, f"规则参数无法生成: {exc}"

    merged_args = dict(rule_args)
    for key, value in (candidate.args or {}).items():
        if key in rule_args and not values_equal(value, rule_args[key]):
            return None, f"LLM 参数与规则冲突: {key}"
        merged_args[key] = value

    try:
        validate_tool_args(candidate.action_type, merged_args)
        validate_business_ids(
            candidate.action_type,
            merged_args,
            material_id=material_id,
            master=master,
            states=states,
        )
    except Exception as exc:  # schema / 业务 ID 非法
        return None, f"参数校验失败: {exc}"

    conflict_ids = {conflict.conflict_id for conflict in conflicts}
    evidence_refs = [ref for ref in candidate.evidence_refs if ref in conflict_ids]
    if not evidence_refs:
        return None, "evidence_refs 未引用任何真实 conflict"

    confidence = calibrate_confidence(
        candidate.confidence_raw,
        states=states,
        conflicts=conflicts,
        confidence_max=confidence_max,
    )
    if not candidate.description.strip():
        return None, "description 为空"

    rec = make_recommendation(
        rec_id="",
        action_type=candidate.action_type,
        args=merged_args,
        description=candidate.description,
        impact_scope=candidate.impact_scope,
        evidence_refs=evidence_refs,
        confidence=confidence,
        source="llm",
        reasoning=candidate.reasoning,
        expected_effect=candidate.expected_effect,
        llm_confidence_raw=candidate.confidence_raw,
        validation_status="valid",
    )
    return rec, "ok"


def split_by_layer(recommendations: Iterable[Recommendation]) -> tuple[list[Recommendation], list[Recommendation]]:
    """主建议=写操作；辅助核查=只读（不得混入主排序，说明书 §16）。"""
    primary: list[Recommendation] = []
    auxiliary: list[Recommendation] = []
    for rec in recommendations:
        if rec.read_only:
            auxiliary.append(rec)
        else:
            primary.append(rec)
    return primary, auxiliary
