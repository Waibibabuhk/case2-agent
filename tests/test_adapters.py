"""适配器层单测：4 系统 payload 映射、相对时间、新鲜度、MISSING 降级、故障注入。

覆盖说明书 §6.2 / §7.1 / §7.2 / §7.4 与 task-1 的验收点：
- payload 去掉 material_id/as_of，raw 保留原始 JSON；
- 相对时间（now / now-10m / now+2d）解析为 UTC；
- TTL 判定 fresh/stale，物料不存在返回 MISSING（不抛异常）；
- `set_simulation` 的 timeout/error 故障注入与恢复。
"""

from __future__ import annotations

import asyncio
import json
from datetime import timedelta

import pytest

from app.adapters.base import (
    FIXED_AS_OF_BASE,
    BaseAdapter,
    clear_simulations,
    get_simulation,
    set_simulation,
)
from app.adapters.erp_adapter import ErpAdapter
from app.adapters.mes_adapter import MesAdapter
from app.adapters.srm_adapter import SrmAdapter
from app.adapters.wms_adapter import WmsAdapter
from app.models.domain import SourceStatus
from app.utils.timeutils import now_utc, parse_time_value, to_utc

ADAPTER_CASES = [
    (ErpAdapter, "ERP", {"kit_ready", "available_qty", "planned_available", "in_transit", "in_production", "reserved"}),
    (
        WmsAdapter,
        "WMS",
        {"physical_available", "receiving_pending", "quality_frozen", "expired_qty", "reserved", "other_warehouse_qty"},
    ),
    (MesAdapter, "MES", {"wip_status", "wip_qty", "work_order_id", "expected_completion"}),
    (SrmAdapter, "SRM", {"lead_time_delayed", "original_date", "promised_date", "supplier_confirm_status", "po_id"}),
]


@pytest.fixture(autouse=True)
def _clean_simulations():
    """每个用例前后清空故障注入，避免用例间互相污染。"""
    clear_simulations()
    yield
    clear_simulations()


# --------------------------------------------------------------------------- #
# payload 映射与契约
# --------------------------------------------------------------------------- #
async def test_erp_payload_mapping():
    state = await ErpAdapter().get_state("MAT-001")
    assert state.material_id == "MAT-001"
    assert state.system == "ERP"
    assert state.source_status is SourceStatus.FRESH
    assert state.payload == {
        "kit_ready": True,
        "available_qty": 120,
        "planned_available": 190,
        "in_transit": 40,
        "in_production": 30,
        "reserved": 10,
    }
    assert "material_id" not in state.payload
    assert "as_of" not in state.payload
    assert state.raw["material_id"] == "MAT-001"
    assert state.raw["as_of"] == "now"
    assert abs((state.as_of - now_utc()).total_seconds()) < 5


@pytest.mark.parametrize(("adapter_cls", "system", "expected_keys"), ADAPTER_CASES)
async def test_payload_contract_and_raw_kept(adapter_cls, system, expected_keys):
    state = await adapter_cls().get_state("MAT-001")
    assert state.system == system
    assert set(state.payload) == expected_keys
    assert "as_of" not in state.payload
    assert "material_id" not in state.payload
    # raw 保留原始 JSON（含 as_of / material_id），作为证据链
    assert state.raw["material_id"] == "MAT-001"
    assert "as_of" in state.raw
    assert state.as_of.tzinfo is not None
    assert state.source_status is SourceStatus.FRESH or state.source_status is SourceStatus.STALE
    assert state.is_usable


async def test_mes_relative_time_parsed_to_utc():
    before = now_utc()
    state = await MesAdapter().get_state("MAT-001")
    expected = parse_time_value(state.payload["expected_completion"])
    assert expected == to_utc(expected)
    lower = before + timedelta(days=2) - timedelta(seconds=5)
    upper = now_utc() + timedelta(days=2) + timedelta(seconds=5)
    assert lower <= expected <= upper


async def test_srm_date_offsets_parsed():
    state = await SrmAdapter().get_state("MAT-001")
    original = parse_time_value(state.payload["original_date"])
    promised = parse_time_value(state.payload["promised_date"])
    # mock: original=now+1d, promised=now+5d
    assert promised - original == timedelta(days=4)
    assert state.payload["supplier_confirm_status"] == "pending"
    assert state.payload["po_id"] == "PO-2001"


# --------------------------------------------------------------------------- #
# 新鲜度 / as_of
# --------------------------------------------------------------------------- #
async def test_wms_stale_by_ttl():
    """MAT-002 的 as_of=now-10m：TTL 60s 判 stale，TTL 3600s 判 fresh。"""
    stale = await WmsAdapter(ttl_sec=60).get_state("MAT-002")
    assert stale.source_status is SourceStatus.STALE
    # STALE 仍可作为降级证据使用（is_usable 仅排除 MISSING）
    assert stale.is_usable is True

    fresh = await WmsAdapter(ttl_sec=3600).get_state("MAT-002")
    assert fresh.source_status is SourceStatus.FRESH


async def test_dynamic_as_of_disabled_uses_fixed_base():
    state = await ErpAdapter(dynamic_as_of=False).get_state("MAT-001")
    assert state.as_of == FIXED_AS_OF_BASE
    assert state.source_status in (SourceStatus.FRESH, SourceStatus.STALE)


async def test_as_of_iso_string_parsed(tmp_path):
    path = tmp_path / "erp.json"
    path.write_text(
        json.dumps(
            {
                "MAT-X": {
                    "material_id": "MAT-X",
                    "kit_ready": True,
                    "available_qty": 5,
                    "as_of": "2026-11-20T09:00:00Z",
                }
            }
        ),
        encoding="utf-8",
    )
    state = await ErpAdapter(mock_path=path, dynamic_as_of=False).get_state("MAT-X")
    assert state.as_of == parse_time_value("2026-11-20T09:00:00Z")
    assert state.payload == {"kit_ready": True, "available_qty": 5}


# --------------------------------------------------------------------------- #
# MISSING 降级
# --------------------------------------------------------------------------- #
async def test_missing_material_returns_missing_state():
    state = await ErpAdapter().get_state("MAT-999")
    assert state.source_status is SourceStatus.MISSING
    assert state.payload == {}
    assert state.raw == {}
    assert state.is_usable is False
    assert abs((state.as_of - now_utc()).total_seconds()) < 5


async def test_missing_mock_file_degrades_to_missing(tmp_path):
    adapter = ErpAdapter(mock_path=tmp_path / "not-exists.json")
    state = await adapter.get_state("MAT-001")
    assert state.source_status is SourceStatus.MISSING
    assert state.payload == {}


# --------------------------------------------------------------------------- #
# 故障注入
# --------------------------------------------------------------------------- #
async def test_simulation_error_raises():
    set_simulation("wms", "error")
    assert get_simulation("WMS") == "error"
    with pytest.raises(RuntimeError, match="WMS"):
        await WmsAdapter().get_state("MAT-001")


async def test_simulation_timeout_hangs_until_deadline():
    set_simulation("WMS", "timeout", delay_sec=5)
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(WmsAdapter().get_state("MAT-001"), timeout=0.05)


async def test_clear_simulations_restores_normal():
    set_simulation("MES", "error")
    clear_simulations()
    assert get_simulation("MES") is None
    state = await MesAdapter().get_state("MAT-001")
    assert state.source_status is not SourceStatus.MISSING


def test_invalid_simulation_mode_rejected():
    with pytest.raises(ValueError):
        set_simulation("WMS", "bogus")  # type: ignore[arg-type]


def test_base_adapter_is_abstract():
    with pytest.raises(TypeError):
        BaseAdapter()  # type: ignore[abstract]
