"""契约层单测：主数据/工具白名单/配置一致性/args_hash/Recommendation 往返。"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.config import CONFIG, ConfigError, validate_startup_config
from app.models.domain import (
    CONFLICT_TYPES,
    Conflict,
    MaterialState,
    Recommendation,
    SourceStatus,
)
from app.models.master_data import load_master_data
from app.models.tools import ACTION_TYPES, TOOL_SPECS, action_type_for_tool
from app.utils.hashutils import args_hash, canonical_json

BASE = datetime(2026, 11, 20, 9, 0, 0, tzinfo=timezone.utc)


def make_state(system: str, payload: dict) -> MaterialState:
    return MaterialState(
        material_id="MAT-001",
        system=system,
        as_of=BASE,
        source_status=SourceStatus.FRESH,
        payload=payload,
    )


# --------------------------------------------------------------------------- #
# 工具白名单
# --------------------------------------------------------------------------- #


def test_tool_count_and_read_write_split():
    assert len(TOOL_SPECS) == 10
    read_tools = [s.name for s in TOOL_SPECS.values() if s.read_only]
    write_tools = [s.name for s in TOOL_SPECS.values() if not s.read_only]
    assert len(read_tools) == 6
    assert sorted(write_tools) == sorted(CONFIG["allowed_write_tools"])


def test_action_types_whitelist():
    assert set(ACTION_TYPES) == {
        "check_wms_receiving",
        "check_wms_quality",
        "expedite_wip",
        "escalate_supplier",
        "cross_warehouse_transfer",
        "delay_schedule",
        "manual_review",
    }
    for spec in ACTION_TYPES.values():
        if spec.tool_name is not None:
            assert TOOL_SPECS[spec.tool_name].read_only is spec.read_only
            assert TOOL_SPECS[spec.tool_name].required_permission == spec.permission
    for tool_name in ("mes.expedite_order", "srm.send_escalation", "wms.transfer_stock", "erp.adjust_schedule"):
        assert action_type_for_tool(tool_name) is not None


def test_startup_config_validation_passes():
    validate_startup_config()


def test_startup_config_validation_rejects_drift():
    broken = dict(CONFIG)
    broken["allowed_write_tools"] = ["erp.adjust_schedule"]
    with pytest.raises(ConfigError):
        validate_startup_config(broken)

    duplicated = dict(CONFIG)
    duplicated["allowed_write_tools"] = list(CONFIG["allowed_write_tools"]) + ["wms.transfer_stock"]
    with pytest.raises(ConfigError):
        validate_startup_config(duplicated)


# --------------------------------------------------------------------------- #
# 主数据
# --------------------------------------------------------------------------- #


def test_master_data_contract():
    master = load_master_data()
    assert master.main_warehouse("MAT-001") == "WH-A"
    assert master.available_warehouses("MAT-001") == ["WH-B"]
    assert master.available_warehouses("MAT-003") == []
    assert master.supplier_of("PO-2001") == "SUP-001"
    assert master.supplier_of("PO-9999") is None
    order_id, order = master.earliest_planned_order("MAT-001")
    assert order_id == "SO-1001"
    assert order["qty"] == 40


# --------------------------------------------------------------------------- #
# 领域契约
# --------------------------------------------------------------------------- #


def test_conflict_requires_whitelisted_type():
    with pytest.raises(ValueError):
        Conflict(
            conflict_id="C-x",
            material_id="MAT-001",
            conflict_type="llm_invented_type",
            severity="high",
            description="x",
            evidence=[make_state("ERP", {"kit_ready": True})],
        )
    conflict = Conflict(
        conflict_id="C-planned_vs_physical-MAT-001",
        material_id="MAT-001",
        conflict_type="planned_vs_physical",
        severity="high",
        description="ERP 判齐套，WMS 实物可拣为 0",
        evidence=[make_state("ERP", {"kit_ready": True}), make_state("WMS", {"physical_available": 0})],
    )
    assert conflict.conflict_type in CONFLICT_TYPES
    assert conflict.data_quality_warning is False


def test_recommendation_roundtrip():
    rec = Recommendation(
        rec_id="R-001",
        action_type="cross_warehouse_transfer",
        tool_name="wms.transfer_stock",
        tool_args={"from_warehouse": "WH-B", "to_warehouse": "WH-A", "material_id": "MAT-001", "qty": 40},
        read_only=False,
        description="从 B 仓调拨 40 件",
        impact_scope="订单 SO-1001",
        confidence=0.82,
        evidence_refs=["C-planned_vs_physical-MAT-001"],
        risk_level="high",
        requires_approval=True,
        source="rule",
    )
    payload = rec.model_dump(mode="json")
    restored = Recommendation.model_validate(payload)
    assert restored == rec
    assert restored.tool_args["qty"] == 40


# --------------------------------------------------------------------------- #
# args_hash
# --------------------------------------------------------------------------- #


def test_args_hash_is_key_order_insensitive():
    a = {"material_id": "MAT-001", "qty": 40}
    b = {"qty": 40, "material_id": "MAT-001"}
    assert args_hash("wms.transfer_stock", a) == args_hash("wms.transfer_stock", b)


def test_args_hash_binds_tool_name_and_payload():
    args = {"material_id": "MAT-001"}
    assert args_hash("erp.get_kit_status", args) != args_hash("wms.get_physical_stock", args)
    assert args_hash("erp.get_kit_status", args) != args_hash("erp.get_kit_status", {"material_id": "MAT-002"})


def test_canonical_json_stable():
    assert canonical_json({"b": 1, "a": "中文"}) == '{"a":"中文","b":1}'
