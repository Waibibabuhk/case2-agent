"""审批路由：纯规则分流（说明书 §9.2 route_approval / §12.2）。

LLM 不参与审批路由（§9.3）：`Recommendation.confidence` 由规则校准后传入，
`tool_name/read_only/requires_approval` 一律以 §9.4 `ACTION_TYPES` 白名单为准，
LLM reasoning 只作为证据写入审批请求。

三类结果：

- `not_required`：只读工具高置信且无数据质量警告，直接执行；
- `pending`：写工具且置信度足够、无数据质量警告 → 创建 ApprovalRequest；
- `escalated`：低置信 / 数据质量警告 / manual_review / 非法 action_type → 转人工。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Rule-based routing: read-only auto-execution, write approval,
# - or escalation. The LLM cannot change this routing.
# --------------------------------------------------------------------------- #

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

from app.approval.store import ApprovalStore
from app.config import CONFIG
from app.models.domain import ApprovalRequest, Conflict, Recommendation
from app.models.tools import action_spec
from app.utils.hashutils import args_hash
from app.utils.timeutils import iso, now_utc

RoutingKind = Literal["not_required", "pending", "escalated", "manual_review"]


@dataclass(slots=True)
class RoutingDecision:
    """审批路由结果。"""

    kind: RoutingKind
    approval_request: ApprovalRequest | None = None
    reason: str | None = None


class ApprovalRouter:
    """按说明书 §9.2 的硬规则把 Recommendation 分流到执行/审批/转人工。"""

    def __init__(self, store: ApprovalStore | None = None) -> None:
        self.store = store if store is not None else ApprovalStore()

    def route(
        self,
        rec: Recommendation,
        *,
        conflicts: list[Conflict],
        data_quality_warning: bool,
        manual_review: bool = False,
        trace_id: str,
    ) -> RoutingDecision:
        """对单条建议做规则分流。

        - `manual_review=True`：直接 escalated，不调用工具、不创建写审批；
        - 只读：confidence >= confidence_auto_execute_threshold 且无数据质量警告 → not_required；
        - 写：confidence < confidence_escalate_threshold 或有数据质量警告 → escalated，
          否则创建 pending ApprovalRequest。
        """
        if manual_review:
            return RoutingDecision(kind="escalated", approval_request=None, reason="manual_review")

        try:
            spec = action_spec(rec.action_type)
        except KeyError:
            return RoutingDecision(
                kind="escalated", approval_request=None, reason=f"unknown_action_type:{rec.action_type}"
            )

        if spec.action_type == "manual_review" or spec.tool_name is None:
            return RoutingDecision(kind="escalated", approval_request=None, reason="manual_review")

        # 9.4 强制：tool_name/read_only 以白名单为准，LLM 不得改写。
        tool_name = spec.tool_name
        if rec.tool_name is not None and rec.tool_name != tool_name:
            return RoutingDecision(
                kind="escalated", approval_request=None, reason=f"tool_name_mismatch:{rec.tool_name}"
            )

        auto_threshold = float(CONFIG["confidence_auto_execute_threshold"])
        escalate_threshold = float(CONFIG["confidence_escalate_threshold"])

        if spec.read_only:
            if data_quality_warning:
                return RoutingDecision(kind="escalated", approval_request=None, reason="data_quality_warning")
            if rec.confidence >= auto_threshold:
                return RoutingDecision(kind="not_required", approval_request=None, reason="read_only_auto_execute")
            return RoutingDecision(kind="escalated", approval_request=None, reason="read_only_low_confidence")

        # ---- 写工具：所有写操作 requires_approval=True（§9.4） ----
        if not bool(CONFIG["write_tools_require_approval"]):
            return RoutingDecision(kind="not_required", approval_request=None, reason="write_approval_disabled")
        if tool_name not in CONFIG["allowed_write_tools"]:
            return RoutingDecision(
                kind="escalated", approval_request=None, reason=f"write_tool_not_allowed:{tool_name}"
            )
        if data_quality_warning:
            return RoutingDecision(kind="escalated", approval_request=None, reason="data_quality_warning")
        if rec.confidence < escalate_threshold:
            return RoutingDecision(kind="escalated", approval_request=None, reason="low_confidence")

        request = self.create_request(rec, conflicts=conflicts, trace_id=trace_id)
        return RoutingDecision(kind="pending", approval_request=request, reason="approval_required")

    def create_request(
        self,
        rec: Recommendation,
        *,
        conflicts: list[Conflict],
        trace_id: str,
    ) -> ApprovalRequest:
        """用 Recommendation.tool_name / tool_args 构造并持久化 pending 审批请求。

        `args_hash` 由 `app.utils.hashutils.args_hash(tool_name, args)` 生成，
        与网关 `execute_tool` 入参保持同一口径（§6.5）；evidence 记录冲突引用的
        系统名列表与摘要，供前端审批弹窗展示。
        """
        tool_name = rec.tool_name
        if tool_name is None:
            spec = action_spec(rec.action_type)
            if spec.tool_name is None:  # pragma: no cover - route() 已拦截
                raise ValueError(f"action_type 无可执行工具: {rec.action_type}")
            tool_name = spec.tool_name
        args = dict(rec.tool_args)
        created_at = now_utc()
        request = ApprovalRequest(
            request_id=str(uuid.uuid4()),
            trace_id=trace_id,
            tool_name=tool_name,
            args=args,
            args_hash=args_hash(tool_name, args),
            evidence=self._build_evidence(conflicts),
            recommendation=rec,
            llm_reasoning=rec.reasoning,
            status="pending",
            execution_state="idle",
            retry_count=0,
            idempotency_key=None,
            approver=None,
            reason=None,
            created_at=created_at,
            expires_at=created_at + timedelta(seconds=int(CONFIG["approval_token_ttl_sec"])),
        )
        return self.store.create(request)

    @staticmethod
    def _build_evidence(conflicts: list[Conflict]) -> list[dict]:
        """冲突 → 审批证据：系统名列表 + 摘要（datetime 已转 ISO 文本）。"""
        evidence: list[dict] = []
        for conflict in conflicts:
            systems = sorted({state.system for state in conflict.evidence})
            evidence.append(
                {
                    "conflict_id": conflict.conflict_id,
                    "conflict_type": conflict.conflict_type,
                    "severity": conflict.severity.value,
                    "systems": systems,
                    "summary": conflict.description,
                    "data_quality_warning": conflict.data_quality_warning,
                    "earliest_available_time": (
                        iso(conflict.earliest_available_time)
                        if conflict.earliest_available_time is not None
                        else None
                    ),
                    "evidence": [
                        {
                            "system": state.system,
                            "as_of": iso(state.as_of),
                            "source_status": state.source_status.value,
                        }
                        for state in conflict.evidence
                    ],
                }
            )
        return evidence
