"""建议生成节点（说明书 §9.2 recommend / §9.4 / §9.4.1）。

流程：
1. 案例记忆检索（仅参考）；
2. LLM 输出 RecommendationCandidate → validators 逐条校验（白名单/schema/业务 ID/evidence）；
3. 规则 baseline 始终生成（作为 fallback，也用于补齐 LLM 候选）；
4. 主建议=写操作（按置信度降序），辅助核查=只读（不进主排序）；
5. 置信度统一校准：raw × freshness × consistency，LLM 额外 clamp 到 llm_confidence_max。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Combines validated LLM candidates with a rule baseline,
# - splits primary write actions from read-only checks.
# --------------------------------------------------------------------------- #

from __future__ import annotations

from typing import Any

from app.agent.args_builder import ArgsBuildError, build_args
from app.agent.context import AgentContext
from app.agent.llm_client import call_llm_checked
from app.agent.serialization import compact_states
from app.agent.validators import (
    RecommendationCandidateList,
    calibrate_confidence,
    make_recommendation,
    split_by_layer,
    validate_candidate,
)
from app.models.agent_state import AgentState
from app.models.domain import Conflict, MaterialState, Recommendation
from app.models.master_data import MockMasterData
from app.utils.timeutils import now_utc

BASELINE_CONFIDENCE: dict[str, float] = {
    "check_wms_receiving": 0.90,
    "check_wms_quality": 0.85,
    "escalate_supplier": 0.78,
    "cross_warehouse_transfer": 0.82,
    "expedite_wip": 0.75,
    "delay_schedule": 0.65,
}

EVIDENCE_BY_ACTION: dict[str, tuple[str, ...]] = {
    "check_wms_receiving": ("planned_vs_physical",),
    "check_wms_quality": ("quality_or_batch_blocked",),
    "escalate_supplier": ("supplier_delay_unreflected",),
    "cross_warehouse_transfer": ("planned_vs_physical", "reservation_mismatch"),
    "expedite_wip": ("wip_not_ready",),
    "delay_schedule": (
        "planned_vs_physical",
        "wip_not_ready",
        "supplier_delay_unreflected",
    ),
}


def _payload(states: dict[str, MaterialState], system: str) -> dict[str, Any]:
    state = states.get(system)
    return state.payload if state is not None else {}


def _num(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _evidence_refs(conflicts: list[Conflict], action_type: str) -> list[str]:
    wanted = EVIDENCE_BY_ACTION.get(action_type, ())
    refs = [conflict.conflict_id for conflict in conflicts if conflict.conflict_type in wanted]
    return refs or [conflict.conflict_id for conflict in conflicts]


def _order_scope(master: MockMasterData, material_id: str) -> str:
    order_ids = [order_id for order_id, _order in master.planned_orders(material_id)]
    return f"订单 {'/'.join(order_ids)}" if order_ids else "相关订单"


def _rule_confidence(action_type: str, states: dict[str, MaterialState], conflicts: list[Conflict]) -> float:
    confidence = calibrate_confidence(
        BASELINE_CONFIDENCE[action_type],
        states=states,
        conflicts=conflicts,
        confidence_max=1.0,
    )
    return confidence


def build_rule_recommendations(
    *,
    material_id: str,
    states: dict[str, MaterialState],
    conflicts: list[Conflict],
    master: MockMasterData,
) -> tuple[list[Recommendation], list[Recommendation]]:
    """规则 baseline：返回 (主建议=写操作, 辅助核查=只读)。"""
    primary: list[Recommendation] = []
    auxiliary: list[Recommendation] = []

    wms = _payload(states, "WMS")
    srm = _payload(states, "SRM")
    mes = _payload(states, "MES")

    receiving_pending = _num(wms.get("receiving_pending"))
    if receiving_pending > 0:
        auxiliary.append(
            make_recommendation(
                rec_id="",
                action_type="check_wms_receiving",
                args={"material_id": material_id},
                description=f"核查 WMS 收货区 {receiving_pending:.0f} 件待上架物料，确认上架时间",
                impact_scope=f"WMS 主仓收货区（{receiving_pending:.0f} 件待上架）",
                evidence_refs=_evidence_refs(conflicts, "check_wms_receiving"),
                confidence=_rule_confidence("check_wms_receiving", states, conflicts),
                source="rule",
                reasoning="收货待上架量与实物缺口吻合，先确认能否快速上架",
                expected_effect=f"确认 {receiving_pending:.0f} 件可上架时间，缩短实物可用缺口",
            )
        )

    blocked = _num(wms.get("quality_frozen")) + _num(wms.get("expired_qty"))
    if blocked > 0:
        auxiliary.append(
            make_recommendation(
                rec_id="",
                action_type="check_wms_quality",
                args={"material_id": material_id},
                description=f"核查 WMS 质检冻结/过期批次 {blocked:.0f} 件，确认可解冻或需报废数量",
                impact_scope=f"WMS 质检冻结批次（{blocked:.0f} 件）",
                evidence_refs=_evidence_refs(conflicts, "check_wms_quality"),
                confidence=_rule_confidence("check_wms_quality", states, conflicts),
                source="rule",
                reasoning="冻结/过期数量直接压缩实物可拣量",
                expected_effect="明确可释放/需报废数量，修正实物可用口径",
            )
        )

    if srm.get("lead_time_delayed") is True:
        try:
            args = build_args(
                "escalate_supplier",
                material_id=material_id,
                states=states,
                master=master,
            )
            primary.append(
                make_recommendation(
                    rec_id="",
                    action_type="escalate_supplier",
                    args=args,
                    description=f"催 SRM 供应商将交期从 {srm.get('promised_date')} 提前至 {args['target_date']}",
                    impact_scope=f"采购单 {args['po_id']}",
                    evidence_refs=_evidence_refs(conflicts, "escalate_supplier"),
                    confidence=_rule_confidence("escalate_supplier", states, conflicts),
                    source="rule",
                    reasoning="供应商确认状态为 pending，交期延迟已影响在途可用量",
                    expected_effect="在途量提前到货，缩小计划与实物时间差",
                )
            )
        except ArgsBuildError:
            pass

    other_qty = _num(wms.get("other_warehouse_qty"))
    if other_qty > 0:
        try:
            args = build_args(
                "cross_warehouse_transfer",
                material_id=material_id,
                states=states,
                master=master,
            )
            primary.append(
                make_recommendation(
                    rec_id="",
                    action_type="cross_warehouse_transfer",
                    args=args,
                    description=f"从 {args['from_warehouse']} 调拨 {args['qty']:.0f} 件到 {args['to_warehouse']}，覆盖实物缺口",
                    impact_scope=_order_scope(master, material_id),
                    evidence_refs=_evidence_refs(conflicts, "cross_warehouse_transfer"),
                    confidence=_rule_confidence("cross_warehouse_transfer", states, conflicts),
                    source="rule",
                    reasoning="其他仓可调拨量可立即覆盖缺口，对计划影响最小",
                    expected_effect=f"WMS 实物可拣 +{args['qty']:.0f}，其他仓 -{args['qty']:.0f}",
                )
            )
        except ArgsBuildError:
            pass

    if mes.get("wip_status") in ("in_progress", "not_started"):
        try:
            args = build_args(
                "expedite_wip",
                material_id=material_id,
                states=states,
                master=master,
            )
            primary.append(
                make_recommendation(
                    rec_id="",
                    action_type="expedite_wip",
                    args=args,
                    description=f"催办在制工单 {args['work_order_id']}，将预计完工提前至 {args['new_expected_completion']}",
                    impact_scope=f"在制工单 {args['work_order_id']}",
                    evidence_refs=_evidence_refs(conflicts, "expedite_wip"),
                    confidence=_rule_confidence("expedite_wip", states, conflicts),
                    source="rule",
                    reasoning="在制量已在 ERP 计入，提前完工可尽快转化为实物可用",
                    expected_effect="在制提前完工，缩短计划与实物的时间差",
                )
            )
        except ArgsBuildError:
            pass

    if not primary:
        earliest = max(
            (conflict.earliest_available_time for conflict in conflicts if conflict.earliest_available_time),
            default=None,
        )
        try:
            args = build_args(
                "delay_schedule",
                material_id=material_id,
                states=states,
                master=master,
                earliest_available_time=earliest,
            )
            primary.append(
                make_recommendation(
                    rec_id="",
                    action_type="delay_schedule",
                    args=args,
                    description=f"将订单 {args['order_id']} 排产延后至 {args['new_schedule_date']}，避免缺料停线",
                    impact_scope=f"订单 {args['order_id']}",
                    evidence_refs=_evidence_refs(conflicts, "delay_schedule"),
                    confidence=_rule_confidence("delay_schedule", states, conflicts),
                    source="rule",
                    reasoning="调拨与催交均不可行，排产延后是兜底方案",
                    expected_effect="避免缺料停线，交付日期后移",
                )
            )
        except ArgsBuildError:
            pass

    primary.sort(key=lambda rec: rec.confidence, reverse=True)
    auxiliary.sort(key=lambda rec: rec.confidence, reverse=True)
    return primary, auxiliary


def _assign_ids(recommendations: list[Recommendation], prefix: str) -> list[Recommendation]:
    return [
        rec.model_copy(update={"rec_id": f"{prefix}-{index:03d}"})
        for index, rec in enumerate(recommendations, start=1)
    ]


async def recommend(state: AgentState, ctx: AgentContext) -> dict[str, Any]:
    """LangGraph 节点：生成主建议 + 辅助核查建议。"""
    material_id = state["material_id"]
    states = state.get("states") or {}
    conflicts = list(state.get("conflicts") or [])
    llm_trace: list[dict] = list(state.get("llm_trace") or [])
    llm_mode = state.get("llm_mode", "rule_fallback")
    llm_error = state.get("llm_error")

    # 1) 案例记忆检索（仅参考，不改规则判定）
    case_memory_refs: list[str] = []
    if ctx.case_store is not None and ctx.config.get("case_memory_enabled", True):
        try:
            memories = ctx.case_store.search(
                material_id,
                conflict_types=sorted({conflict.conflict_type for conflict in conflicts}),
            )
            case_memory_refs = [memory.case_id for memory in memories]
        except Exception:
            case_memory_refs = []

    # 2) LLM 候选
    llm_primary: list[Recommendation] = []
    llm_auxiliary: list[Recommendation] = []
    discarded: list[dict[str, str]] = []
    if ctx.llm_enabled and conflicts:
        payload = {
            "material_id": material_id,
            "trace_id": ctx.trace_id,
            "conflicts": [conflict.model_dump(mode="json") for conflict in conflicts],
            "states": compact_states(states),
            "case_memory": case_memory_refs,
        }
        candidates_result, mode = await call_llm_checked(
            ctx.llm, "propose_recommendations", payload, RecommendationCandidateList, ctx.trace_id
        )
        if candidates_result is not None:
            max_candidates = int(ctx.config.get("llm_max_recommendation_candidates", 5))
            accepted: list[Recommendation] = []
            for candidate in candidates_result.candidates[:max_candidates]:
                rec, reason = validate_candidate(
                    candidate,
                    material_id=material_id,
                    states=states,
                    master=ctx.master,
                    conflicts=conflicts,
                    confidence_max=float(ctx.config.get("llm_confidence_max", 0.95)),
                    earliest_available_time=max(
                        (
                            conflict.earliest_available_time
                            for conflict in conflicts
                            if conflict.earliest_available_time
                        ),
                        default=None,
                    ),
                )
                if rec is None:
                    discarded.append({"action_type": candidate.action_type, "reason": reason})
                else:
                    accepted.append(rec)
            # 同一 action_type 只保留置信度最高的一条（真实模型可能重复给出）
            deduped: dict[str, Recommendation] = {}
            for rec in accepted:
                current = deduped.get(rec.action_type)
                if current is None or rec.confidence > current.confidence:
                    deduped[rec.action_type] = rec
            accepted = list(deduped.values())
            llm_primary, llm_auxiliary = split_by_layer(accepted)
            if llm_primary or llm_auxiliary:
                llm_mode = "llm"
        llm_trace.append(
            {
                "node": "propose_recommendations",
                "mode": mode,
                "accepted": len(llm_primary) + len(llm_auxiliary),
                "discarded": discarded,
            }
        )
        if not (llm_primary or llm_auxiliary) and mode == "rule_fallback":
            llm_error = "LLM 建议生成失败，使用规则 baseline"

    # 3) 规则 baseline（fallback + 补齐）
    rule_primary, rule_auxiliary = build_rule_recommendations(
        material_id=material_id,
        states=states,
        conflicts=conflicts,
        master=ctx.master,
    )

    if llm_primary:
        primary = list(llm_primary)
        existing = {rec.action_type for rec in primary}
        for fallback_rec in rule_primary:
            if len(primary) >= 2:
                break
            if fallback_rec.action_type not in existing:
                primary.append(fallback_rec.model_copy(update={"validation_status": "fallback"}))
                existing.add(fallback_rec.action_type)
    else:
        primary = list(rule_primary)

    if llm_auxiliary:
        auxiliary = list(llm_auxiliary)
        existing_aux = {rec.action_type for rec in auxiliary}
        for fallback_rec in rule_auxiliary:
            if fallback_rec.action_type not in existing_aux:
                auxiliary.append(fallback_rec)
                existing_aux.add(fallback_rec.action_type)
    else:
        auxiliary = list(rule_auxiliary)

    primary.sort(key=lambda rec: rec.confidence, reverse=True)
    auxiliary.sort(key=lambda rec: rec.confidence, reverse=True)
    primary = _assign_ids(primary, "R")
    auxiliary = _assign_ids(auxiliary, "R-AUX")

    step = {
        "node": "recommend",
        "output": {
            "status": "waiting_selection",
            "recommendations": [rec.model_dump(mode="json") for rec in primary],
            "auxiliary_recommendations": [rec.model_dump(mode="json") for rec in auxiliary],
            "case_memory_refs": case_memory_refs,
            "llm_mode": llm_mode,
        },
    }
    return {
        "recommendations": primary,
        "auxiliary_recommendations": auxiliary,
        "case_memory_refs": case_memory_refs,
        "status": "waiting_selection",
        "llm_mode": llm_mode,
        "llm_trace": llm_trace,
        "llm_error": llm_error,
        "trace": list(state.get("trace") or []) + [step],
        "last_updated_at": now_utc(),
    }
