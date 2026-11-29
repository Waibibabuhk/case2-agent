"""规则事实层验收测试（说明书 §9.2 / §14 单元测试 / §17.7）。

覆盖 task-4 要求的规则项：
- 6 种 conflict_type 各命中一条，severity 为规则默认值；
- MAT-001 四类矛盾同时命中；
- cross_validate：severity 仅提升一次、high 封顶、仅提升相关 conflict；
- manual_review 闸门（关键系统 MISSING/STALE 且无冲突）；
- 置信度 FRESH vs STALE（fresh 1.0 / stale 0.6 / missing 0.3）与 LLM clamp；
- 建议分层：主列表只含写操作，只读核查进 auxiliary。

全部是纯函数/单节点级测试，不依赖 LLM 网络，也不写审批数据。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app.agent.nodes.cross_validate import (
    cross_validate_conflicts,
    needs_manual_review,
)
from app.agent.nodes.detect_conflict import detect_conflicts
from app.agent.nodes.recommend import build_rule_recommendations
from app.agent.nodes.route_approval import route_approval
from app.agent.validators import (
    calibrate_confidence,
    consistency_factor,
    freshness_factor,
    split_by_layer,
    validate_candidate,
)
from app.config import CONFIG
from app.models.domain import (
    CONFLICT_TYPES,
    Conflict,
    MaterialState,
    RecommendationCandidate,
    Severity,
    SourceStatus,
)
from app.models.master_data import load_master_data
from app.models.tools import ACTION_TYPES, TOOL_SPECS
from app.utils.timeutils import iso

BASE = datetime(2026, 11, 20, 9, 0, 0, tzinfo=timezone.utc)
MATERIAL = "MAT-001"


# --------------------------------------------------------------------------- #
# 构造器
# --------------------------------------------------------------------------- #


def make_state(
    system: str,
    payload: dict,
    *,
    as_of: datetime = BASE,
    source_status: SourceStatus = SourceStatus.FRESH,
) -> MaterialState:
    return MaterialState(
        material_id=MATERIAL,
        system=system,
        as_of=as_of,
        source_status=source_status,
        payload=payload,
    )


def make_conflict(
    conflict_type: str,
    severity: Severity | str,
    evidence: list[MaterialState],
    *,
    data_quality_warning: bool = False,
) -> Conflict:
    return Conflict(
        conflict_id=f"C-{conflict_type}-{MATERIAL}",
        material_id=MATERIAL,
        conflict_type=conflict_type,
        severity=severity,
        description=f"{conflict_type} 测试冲突",
        evidence=evidence,
        data_quality_warning=data_quality_warning,
    )


def mat001_states(*, wms_status: SourceStatus = SourceStatus.FRESH) -> dict[str, MaterialState]:
    """与 mock_data 一致的 MAT-001 四系统状态（as_of 全部同刻，不触发 sync_lag）。"""
    return {
        "ERP": make_state(
            "ERP",
            {
                "kit_ready": True,
                "available_qty": 120,
                "planned_available": 190,
                "in_transit": 40,
                "in_production": 30,
                "reserved": 10,
            },
        ),
        "WMS": make_state(
            "WMS",
            {
                "physical_available": 0,
                "receiving_pending": 40,
                "quality_frozen": 0,
                "expired_qty": 0,
                "reserved": 0,
                "other_warehouse_qty": 40,
            },
            source_status=wms_status,
        ),
        "MES": make_state(
            "MES",
            {
                "wip_status": "in_progress",
                "wip_qty": 30,
                "work_order_id": "WO-5001",
                "expected_completion": iso(BASE + timedelta(days=2)),
            },
        ),
        "SRM": make_state(
            "SRM",
            {
                "lead_time_delayed": True,
                "original_date": iso(BASE + timedelta(days=1)),
                "promised_date": iso(BASE + timedelta(days=5)),
                "supplier_confirm_status": "pending",
                "po_id": "PO-2001",
            },
        ),
    }


# --------------------------------------------------------------------------- #
# 6 种 conflict_type 各一条（§9.2 事实层规则表 / §14 第 1 行）
# --------------------------------------------------------------------------- #


def _case_planned_vs_physical() -> dict[str, MaterialState]:
    return {
        "ERP": make_state(
            "ERP",
            {"kit_ready": True, "available_qty": 120, "planned_available": 190,
             "in_transit": 0, "in_production": 0, "reserved": 0},
        ),
        "WMS": make_state(
            "WMS",
            {"physical_available": 0, "receiving_pending": 40, "quality_frozen": 0,
             "expired_qty": 0, "reserved": 0, "other_warehouse_qty": 40},
        ),
    }


def _case_wip_not_ready() -> dict[str, MaterialState]:
    return {
        "ERP": make_state(
            "ERP",
            {"kit_ready": False, "available_qty": 50, "in_transit": 0,
             "in_production": 30, "reserved": 0},
        ),
        "MES": make_state(
            "MES",
            {"wip_status": "in_progress", "wip_qty": 30, "work_order_id": "WO-5001",
             "expected_completion": iso(BASE + timedelta(days=2))},
        ),
    }


def _case_supplier_delay_unreflected() -> dict[str, MaterialState]:
    return {
        "ERP": make_state(
            "ERP",
            {"kit_ready": False, "available_qty": 50, "in_transit": 40,
             "in_production": 0, "reserved": 0},
        ),
        "SRM": make_state(
            "SRM",
            {"lead_time_delayed": True, "promised_date": iso(BASE + timedelta(days=5)),
             "supplier_confirm_status": "pending", "po_id": "PO-2001"},
        ),
    }


def _case_sync_lag() -> dict[str, MaterialState]:
    return {
        "ERP": make_state(
            "ERP",
            {"kit_ready": False, "available_qty": 50, "in_transit": 0,
             "in_production": 0, "reserved": 0},
            as_of=BASE,
        ),
        "WMS": make_state(
            "WMS",
            {"physical_available": 10, "receiving_pending": 0, "quality_frozen": 0,
             "expired_qty": 0, "reserved": 0, "other_warehouse_qty": 0},
            as_of=BASE + timedelta(seconds=int(CONFIG["data_ttl_sec"]) + 1),
        ),
    }


def _case_reservation_mismatch() -> dict[str, MaterialState]:
    return {
        "ERP": make_state(
            "ERP",
            {"kit_ready": False, "available_qty": 0, "in_transit": 0,
             "in_production": 0, "reserved": 10},
        ),
        "WMS": make_state(
            "WMS",
            {"physical_available": 0, "receiving_pending": 0, "quality_frozen": 0,
             "expired_qty": 0, "reserved": 0, "other_warehouse_qty": 0},
        ),
    }


def _case_quality_or_batch_blocked() -> dict[str, MaterialState]:
    return {
        "ERP": make_state(
            "ERP",
            {"kit_ready": False, "available_qty": 50, "in_transit": 0,
             "in_production": 0, "reserved": 0},
        ),
        "WMS": make_state(
            "WMS",
            {"physical_available": 50, "receiving_pending": 0, "quality_frozen": 20,
             "expired_qty": 0, "reserved": 0, "other_warehouse_qty": 0},
        ),
    }


@pytest.mark.parametrize(
    ("conflict_type", "builder", "expected_severity"),
    [
        ("planned_vs_physical", _case_planned_vs_physical, Severity.HIGH),
        ("wip_not_ready", _case_wip_not_ready, Severity.MEDIUM),
        ("supplier_delay_unreflected", _case_supplier_delay_unreflected, Severity.MEDIUM),
        ("sync_lag", _case_sync_lag, Severity.LOW),
        ("reservation_mismatch", _case_reservation_mismatch, Severity.MEDIUM),
        ("quality_or_batch_blocked", _case_quality_or_batch_blocked, Severity.HIGH),
    ],
)
def test_each_conflict_type_detected_with_default_severity(conflict_type, builder, expected_severity):
    """6 种 conflict_type 各命中一条，severity 仅规则默认值（§9.2 / §14 第 1 行）。"""
    conflicts = detect_conflicts(
        builder(),
        material_id=MATERIAL,
        data_ttl_sec=int(CONFIG["data_ttl_sec"]),
    )
    assert [conflict.conflict_type for conflict in conflicts] == [conflict_type]
    conflict = conflicts[0]
    assert conflict.conflict_id == f"C-{conflict_type}-{MATERIAL}"
    assert conflict.material_id == MATERIAL
    assert conflict.conflict_type in CONFLICT_TYPES
    assert conflict.severity is expected_severity
    assert conflict.data_quality_warning is False
    assert conflict.description
    assert conflict.evidence


def test_mat001_hits_four_conflict_types():
    """MAT-001 当前 mock 命中四类矛盾（§17.2 / §14 第 2 行）。"""
    conflicts = detect_conflicts(mat001_states(), material_id=MATERIAL, data_ttl_sec=int(CONFIG["data_ttl_sec"]))
    by_type = {conflict.conflict_type: conflict for conflict in conflicts}
    assert set(by_type) == {
        "planned_vs_physical",
        "wip_not_ready",
        "supplier_delay_unreflected",
        "reservation_mismatch",
    }
    assert by_type["planned_vs_physical"].severity is Severity.HIGH
    assert by_type["wip_not_ready"].severity is Severity.MEDIUM
    assert by_type["supplier_delay_unreflected"].severity is Severity.MEDIUM
    assert by_type["reservation_mismatch"].severity is Severity.MEDIUM
    expected_evidence = {
        "planned_vs_physical": {"ERP", "WMS"},
        "wip_not_ready": {"ERP", "MES"},
        "supplier_delay_unreflected": {"ERP", "SRM"},
        "reservation_mismatch": {"ERP", "WMS"},
    }
    for conflict in conflicts:
        assert {state.system for state in conflict.evidence} == expected_evidence[conflict.conflict_type]


# --------------------------------------------------------------------------- #
# cross_validate：severity 唯一提升、high 封顶、仅提升相关 conflict
# --------------------------------------------------------------------------- #


def test_cross_validate_elevates_only_related_conflict_once_and_caps_at_high():
    """SRM unreachable 只提升引用 SRM 的 conflict，且 medium→high 只升一级（§9.2 / §14 第 3 行）。"""
    states = mat001_states()
    unreachable = states["SRM"].model_copy(
        update={"payload": {**states["SRM"].payload, "supplier_confirm_status": "unreachable"}}
    )
    states["SRM"] = unreachable
    conflicts = [
        make_conflict("planned_vs_physical", Severity.HIGH, [states["ERP"], states["WMS"]]),
        make_conflict("wip_not_ready", Severity.MEDIUM, [states["ERP"], states["MES"]]),
        make_conflict("supplier_delay_unreflected", Severity.MEDIUM, [states["ERP"], states["SRM"]]),
    ]

    validated = cross_validate_conflicts(conflicts, states)
    by_type = {conflict.conflict_type: conflict for conflict in validated}

    # 仅引用 SRM 的 conflict 被提升：medium → high；其他 conflict severity 不变。
    assert by_type["supplier_delay_unreflected"].severity is Severity.HIGH
    assert by_type["planned_vs_physical"].severity is Severity.HIGH  # 本来就是 high，不变
    assert by_type["wip_not_ready"].severity is Severity.MEDIUM
    # 数据质量警告不受 SRM unreachable 影响（证据本身都 FRESH）。
    assert all(conflict.data_quality_warning is False for conflict in validated)
    # 只提升一次：不是「medium→high→high」之外的任何额外状态。
    assert sum(conflict.severity is Severity.HIGH for conflict in validated) == 2


def test_cross_validate_low_escalates_one_step_and_high_is_capped():
    """data_quality_warning 触发 low→medium 唯一一次提升；high 封顶，不越界。"""
    states = mat001_states(wms_status=SourceStatus.STALE)
    low_conflict = make_conflict(
        "sync_lag",
        Severity.LOW,
        [
            states["ERP"],
            states["WMS"],  # STALE
        ],
    )
    high_conflict = make_conflict(
        "quality_or_batch_blocked",
        Severity.HIGH,
        [states["ERP"], states["WMS"]],  # STALE
    )
    validated = cross_validate_conflicts([low_conflict, high_conflict], states)

    assert validated[0].severity is Severity.MEDIUM  # 只升一级，不直接到 high
    assert validated[0].data_quality_warning is True
    assert validated[1].severity is Severity.HIGH  # high 封顶
    assert validated[1].data_quality_warning is True


def test_cross_validate_data_quality_warning_only_marks_related_conflict():
    """STALE 只让引用该系统的 conflict 带 data_quality_warning 并提升。"""
    states = mat001_states()
    states["MES"] = states["MES"].model_copy(update={"source_status": SourceStatus.STALE})
    conflicts = [
        make_conflict("planned_vs_physical", Severity.MEDIUM, [states["ERP"], states["WMS"]]),
        make_conflict("wip_not_ready", Severity.MEDIUM, [states["ERP"], states["MES"]]),
    ]
    validated = cross_validate_conflicts(conflicts, states)
    planned, wip = validated
    assert planned.data_quality_warning is False
    assert planned.severity is Severity.MEDIUM
    assert wip.data_quality_warning is True
    assert wip.severity is Severity.HIGH


def test_cross_validate_computes_earliest_available_time_from_evidence_systems():
    """earliest_available_time = max(MES.expected_completion, SRM.promised_date)（按证据系统取）。"""
    states = mat001_states()
    expected = datetime.fromisoformat(states["MES"].payload["expected_completion"])
    promised = datetime.fromisoformat(states["SRM"].payload["promised_date"])
    wip_conflict = make_conflict("wip_not_ready", Severity.MEDIUM, [states["ERP"], states["MES"]])
    supplier_conflict = make_conflict(
        "supplier_delay_unreflected", Severity.MEDIUM, [states["ERP"], states["SRM"]]
    )
    planned_conflict = make_conflict("planned_vs_physical", Severity.HIGH, [states["ERP"], states["WMS"]])

    validated = cross_validate_conflicts([wip_conflict, supplier_conflict, planned_conflict], states)
    assert validated[0].earliest_available_time == expected
    assert validated[1].earliest_available_time == promised
    assert validated[2].earliest_available_time is None


# --------------------------------------------------------------------------- #
# manual_review 闸门（§9.1 / §9.2 / §16「关键系统 MISSING 不得静默结束」）
# --------------------------------------------------------------------------- #


def test_manual_review_when_critical_system_missing_and_no_conflict():
    states = {
        "MES": make_state("MES", {"wip_status": "completed"}),
        "SRM": make_state("SRM", {"lead_time_delayed": False}),
    }
    manual_review, reason = needs_manual_review(states, [])
    assert manual_review is True
    assert reason is not None
    assert "ERP" in reason and "WMS" in reason


def test_no_manual_review_when_four_systems_fresh():
    states = mat001_states()
    assert needs_manual_review(states, []) == (False, None)


def test_manual_review_when_all_four_systems_stale():
    states = {
        system: state.model_copy(update={"source_status": SourceStatus.STALE})
        for system, state in mat001_states().items()
    }
    manual_review, reason = needs_manual_review(states, [])
    assert manual_review is True
    assert reason is not None and "过期" in reason


def test_no_manual_review_when_conflicts_exist():
    """有可判定的主冲突时不得走 manual_review（否则会压制建议生成）。"""
    states = {"MES": make_state("MES", {"wip_status": "completed"})}
    conflicts = [make_conflict("planned_vs_physical", Severity.HIGH, [make_state("ERP", {"kit_ready": True})])]
    assert needs_manual_review(states, conflicts) == (False, None)


async def test_route_approval_manual_review_escalates_without_touching_tools():
    """route_approval 的 manual_review 分支：直接 escalated，不执行工具、不创建写审批。"""
    state = {
        "manual_review": True,
        "manual_review_reason": "关键系统数据缺失且无法判定：ERP,WMS",
        "selected_rec": "R-001",
        "conflicts": [],
    }
    # manual_review 分支在任何 ctx 依赖之前返回，可用最小占位 ctx。
    result = await route_approval(state, SimpleNamespace())
    assert result["status"] == "escalated"
    assert result["approval_status"] == "escalated"
    assert result["route_kind"] == "escalated"
    assert result["escalation_reason"] == "关键系统数据缺失且无法判定：ERP,WMS"
    assert "approval_request_id" not in result
    assert result["error"] is None
    assert result["trace"][-1]["node"] == "route_approval"
    assert result["trace"][-1]["output"]["kind"] == "manual_review"


# --------------------------------------------------------------------------- #
# 置信度校准：FRESH vs STALE vs MISSING（§9.2 recommend 第 7 条 / §14 第 5 行）
# --------------------------------------------------------------------------- #


def test_freshness_factor_fresh_stale_missing():
    fresh = {system: state for system, state in mat001_states().items()}
    assert freshness_factor(fresh) == 1.0

    stale = {system: state.model_copy(update={"source_status": SourceStatus.STALE}) for system, state in fresh.items()}
    assert freshness_factor(stale) == pytest.approx(0.6)

    missing = {system: state.model_copy(update={"source_status": SourceStatus.MISSING}) for system, state in fresh.items()}
    assert freshness_factor(missing) == pytest.approx(0.3)

    # 只要存在 STALE 就是 0.6（STALE 优先于 MISSING）；空状态按最差 0.3。
    mixed = dict(fresh)
    mixed["WMS"] = mixed["WMS"].model_copy(update={"source_status": SourceStatus.STALE})
    mixed["SRM"] = mixed["SRM"].model_copy(update={"source_status": SourceStatus.MISSING})
    assert freshness_factor(mixed) == pytest.approx(0.6)
    assert freshness_factor({}) == pytest.approx(0.3)


def test_consistency_factor_and_calibration_clamp():
    conflict = make_conflict("planned_vs_physical", Severity.HIGH, [])
    clean = make_conflict("planned_vs_physical", Severity.HIGH, [], data_quality_warning=False)
    warned = make_conflict("wip_not_ready", Severity.MEDIUM, [], data_quality_warning=True)
    assert consistency_factor([clean]) == 1.0
    assert consistency_factor([clean, warned]) == pytest.approx(0.8)

    fresh = mat001_states()
    stale = {system: state.model_copy(update={"source_status": SourceStatus.STALE}) for system, state in fresh.items()}
    missing = {system: state.model_copy(update={"source_status": SourceStatus.MISSING}) for system, state in fresh.items()}

    fresh_conf = calibrate_confidence(0.9, states=fresh, conflicts=[conflict], confidence_max=0.95)
    stale_conf = calibrate_confidence(0.9, states=stale, conflicts=[conflict], confidence_max=0.95)
    missing_conf = calibrate_confidence(0.9, states=missing, conflicts=[conflict], confidence_max=0.95)
    assert fresh_conf == pytest.approx(0.9)
    assert stale_conf == pytest.approx(0.54)  # 0.9 * 0.6
    assert missing_conf == pytest.approx(0.27)  # 0.9 * 0.3
    assert stale_conf < fresh_conf  # STALE 显著更低
    # clamp 到 llm_confidence_max；负值下限为 0。
    assert calibrate_confidence(0.99, states=fresh, conflicts=[conflict], confidence_max=0.5) == pytest.approx(0.5)
    assert calibrate_confidence(-0.5, states=fresh, conflicts=[conflict], confidence_max=0.95) == 0.0


def test_validate_candidate_uses_calibrated_confidence():
    """LLM 合法候选使用 raw × freshness × consistency 的校准值，而非 raw。"""
    master = load_master_data()
    states = mat001_states()
    conflicts = detect_conflicts(states, material_id=MATERIAL, data_ttl_sec=int(CONFIG["data_ttl_sec"]))
    candidate = RecommendationCandidate(
        action_type="cross_warehouse_transfer",
        args={"from_warehouse": "WH-B", "to_warehouse": "WH-A", "material_id": MATERIAL, "qty": 40},
        description="从 B 仓调拨 40 件",
        impact_scope="订单 SO-1001",
        evidence_refs=[conflicts[0].conflict_id],
        reasoning="其他仓可调拨 40 件",
        expected_effect="WMS 实物 +40",
        confidence_raw=0.9,
    )
    rec, reason = validate_candidate(
        candidate,
        material_id=MATERIAL,
        states=states,
        master=master,
        conflicts=conflicts,
        confidence_max=float(CONFIG["llm_confidence_max"]),
    )
    assert reason == "ok"
    assert rec is not None
    assert rec.source == "llm"
    assert rec.confidence == pytest.approx(0.9)
    assert rec.llm_confidence_raw == pytest.approx(0.9)
    assert rec.tool_args["qty"] == 40

    # 任一来源 STALE 后校准值降到 0.54，且不超过 llm_confidence_max。
    stale_states = {
        system: state.model_copy(update={"source_status": SourceStatus.STALE}) for system, state in states.items()
    }
    stale_rec, stale_reason = validate_candidate(
        candidate,
        material_id=MATERIAL,
        states=stale_states,
        master=master,
        conflicts=conflicts,
        confidence_max=float(CONFIG["llm_confidence_max"]),
    )
    assert stale_reason == "ok"
    assert stale_rec is not None
    assert stale_rec.confidence == pytest.approx(0.54)
    assert stale_rec.confidence < rec.confidence
    assert stale_rec.confidence <= float(CONFIG["llm_confidence_max"])


# --------------------------------------------------------------------------- #
# 建议分层（§9.2 recommend / §16「只读核查建议不得混入主排序」）
# --------------------------------------------------------------------------- #


def test_rule_recommendation_layering_primary_and_auxiliary():
    states = mat001_states()
    conflicts = detect_conflicts(states, material_id=MATERIAL, data_ttl_sec=int(CONFIG["data_ttl_sec"]))
    master = load_master_data()
    primary, auxiliary = build_rule_recommendations(
        material_id=MATERIAL,
        states=states,
        conflicts=conflicts,
        master=master,
    )

    assert len(primary) >= 2
    assert len(auxiliary) >= 1
    # 主列表只含写操作，且 requires_approval / tool_name 按 9.4 白名单填充。
    for rec in primary:
        assert rec.read_only is False
        assert rec.requires_approval is True
        assert rec.tool_name is not None
        assert rec.tool_args
        assert ACTION_TYPES[rec.action_type].read_only is False
        assert TOOL_SPECS[rec.tool_name].read_only is False
    # 辅助核查全部只读，不得混入主列表。
    for rec in auxiliary:
        assert rec.read_only is True
        assert rec.requires_approval is False
        assert ACTION_TYPES[rec.action_type].read_only is True
    assert not ({rec.action_type for rec in primary} & {rec.action_type for rec in auxiliary})
    # 主/辅各自按置信度降序。
    assert [rec.confidence for rec in primary] == sorted((rec.confidence for rec in primary), reverse=True)
    assert [rec.confidence for rec in auxiliary] == sorted((rec.confidence for rec in auxiliary), reverse=True)
    # 9.2 规则 baseline：调拨 0.82 / 催办 0.78 / MES 催办 0.75；辅助收货核查 0.9。
    assert primary[0].action_type == "cross_warehouse_transfer"
    assert primary[0].confidence == pytest.approx(0.82)
    assert {rec.action_type for rec in primary} == {
        "cross_warehouse_transfer",
        "escalate_supplier",
        "expedite_wip",
    }
    assert auxiliary[0].action_type == "check_wms_receiving"
    assert auxiliary[0].confidence == pytest.approx(0.9)

    # split_by_layer 必须得到同一分层结果。
    split_primary, split_auxiliary = split_by_layer(list(primary) + list(auxiliary))
    assert {rec.action_type for rec in split_primary} == {rec.action_type for rec in primary}
    assert {rec.action_type for rec in split_auxiliary} == {rec.action_type for rec in auxiliary}
