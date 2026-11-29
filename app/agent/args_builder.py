"""写操作参数生成器（说明书 §9.4.1）。

规则 fallback 与 LLM 候选补齐都只能通过本模块生成 tool_args；
所有业务 ID 必须来自 master_data 或已观察到的 payload，杜绝 LLM 编造。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Builds write-tool arguments deterministically from observed
# - payloads and master data; never trusts LLM-invented IDs.
# --------------------------------------------------------------------------- #

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import jsonschema

from app.models.domain import MaterialState
from app.models.master_data import MockMasterData
from app.models.tools import TOOL_SPECS, action_spec
from app.utils.timeutils import iso, max_datetime, min_datetime, now_utc, parse_time_value


class ArgsBuildError(ValueError):
    """参数无法生成（缺主数据、缺观察值、数量非正等）。"""


# --------------------------------------------------------------------------- #
# payload 访问辅助
# --------------------------------------------------------------------------- #


def system_payload(states: dict[str, MaterialState], system: str) -> dict[str, Any]:
    state = states.get(system)
    if state is None:
        return {}
    return state.payload


def as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def as_time(value: Any, *, base: datetime | None = None) -> datetime | None:
    if value is None or value == "":
        return None
    try:
        return parse_time_value(value, base=base)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# 9.4.1 四个写动作
# --------------------------------------------------------------------------- #


def _build_transfer(
    material_id: str, states: dict[str, MaterialState], master: MockMasterData, base: datetime
) -> dict[str, Any]:
    available = master.available_warehouses(material_id)
    main = master.main_warehouse(material_id)
    if not available or not main:
        raise ArgsBuildError("主数据缺少可调拨仓或主仓")
    from_warehouse = available[0]
    if from_warehouse == main:
        raise ArgsBuildError("可调拨仓与主仓相同，无法调拨")

    wms = system_payload(states, "WMS")
    erp = system_payload(states, "ERP")
    other_qty = as_float(wms.get("other_warehouse_qty"))
    planned_available = as_float(erp.get("planned_available", erp.get("available_qty")))
    physical_available = as_float(wms.get("physical_available"))
    gap = max(0.0, planned_available - physical_available)
    qty = min(other_qty, gap)
    if qty <= 0:
        raise ArgsBuildError("其他仓可调拨量为 0 或实物缺口为 0")
    return {
        "from_warehouse": from_warehouse,
        "to_warehouse": main,
        "material_id": material_id,
        "qty": qty,
    }


def _build_escalation(
    material_id: str, states: dict[str, MaterialState], master: MockMasterData, base: datetime
) -> dict[str, Any]:
    srm = system_payload(states, "SRM")
    po_id = srm.get("po_id")
    if not po_id or master.purchase_order(str(po_id)) is None:
        raise ArgsBuildError("SRM po_id 缺失或不在主数据中")
    supplier_id = master.supplier_of(str(po_id))
    if supplier_id is None:
        raise ArgsBuildError("采购单缺少合法供应商")

    mes = system_payload(states, "MES")
    expected_completion = as_time(mes.get("expected_completion"), base=base)
    promised_date = as_time(srm.get("promised_date"), base=base)
    target = min_datetime(expected_completion, promised_date)
    if target is None:
        raise ArgsBuildError("MES 预计完工时间与 SRM 承诺交期均缺失")
    return {
        "po_id": str(po_id),
        "supplier_id": supplier_id,
        "material_id": material_id,
        "target_date": iso(target),
    }


def _build_expedite(
    material_id: str, states: dict[str, MaterialState], master: MockMasterData, base: datetime
) -> dict[str, Any]:
    mes = system_payload(states, "MES")
    work_order_id = mes.get("work_order_id")
    if not work_order_id:
        raise ArgsBuildError("MES 缺少在制工单号")
    expected = as_time(mes.get("expected_completion"), base=base)
    earliest = base + timedelta(days=1)
    if expected is not None:
        shortened = expected - timedelta(days=2)
        new_completion = max_datetime(earliest, shortened)
    else:
        new_completion = earliest
    assert new_completion is not None
    return {
        "work_order_id": str(work_order_id),
        "material_id": material_id,
        "new_expected_completion": iso(new_completion),
    }


def _build_delay(
    material_id: str,
    states: dict[str, MaterialState],
    master: MockMasterData,
    base: datetime,
    earliest_available_time: datetime | None,
) -> dict[str, Any]:
    earliest_order = master.earliest_planned_order(material_id)
    if earliest_order is None:
        raise ArgsBuildError("主数据中无该物料 planned 订单")
    order_id, _order = earliest_order
    srm = system_payload(states, "SRM")
    promised = as_time(srm.get("promised_date"), base=base)
    new_schedule = max_datetime(earliest_available_time, promised)
    return {
        "order_id": order_id,
        "material_id": material_id,
        "new_schedule_date": iso(new_schedule) if new_schedule is not None else iso(base),
    }


def build_args(
    action_type: str,
    *,
    material_id: str,
    states: dict[str, MaterialState],
    master: MockMasterData,
    earliest_available_time: datetime | None = None,
    base: datetime | None = None,
) -> dict[str, Any]:
    """按 9.4.1 生成写操作参数；失败抛 ArgsBuildError。

    只读核查动作只返回 `{"material_id": ...}`。
    """
    anchor = base or now_utc()
    spec = action_spec(action_type)
    if spec.read_only:
        return {"material_id": material_id}
    if action_type == "cross_warehouse_transfer":
        return _build_transfer(material_id, states, master, anchor)
    if action_type == "escalate_supplier":
        return _build_escalation(material_id, states, master, anchor)
    if action_type == "expedite_wip":
        return _build_expedite(material_id, states, master, anchor)
    if action_type == "delay_schedule":
        return _build_delay(material_id, states, master, anchor, earliest_available_time)
    raise ArgsBuildError(f"action_type 无参数生成规则: {action_type}")


# --------------------------------------------------------------------------- #
# 校验：schema + 业务 ID
# --------------------------------------------------------------------------- #


def validate_tool_args(action_type: str, args: dict[str, Any]) -> None:
    """args 必须通过目标工具 input_schema。"""
    spec = action_spec(action_type)
    if spec.tool_name is None:
        raise ArgsBuildError(f"{action_type} 没有对应工具")
    tool = TOOL_SPECS[spec.tool_name]
    jsonschema.validate(instance=args, schema=tool.input_schema)


def _ids_in_master(action_type: str, args: dict[str, Any], master: MockMasterData) -> bool:
    if action_type == "cross_warehouse_transfer":
        return args.get("from_warehouse") in master.warehouses and args.get("to_warehouse") in master.warehouses
    if action_type == "escalate_supplier":
        po_id = args.get("po_id")
        return bool(po_id) and master.purchase_order(str(po_id)) is not None and master.supplier_of(str(po_id)) is not None
    if action_type == "delay_schedule":
        order_id = args.get("order_id")
        return bool(order_id) and order_id in master.orders
    if action_type == "expedite_wip":
        return bool(args.get("work_order_id"))
    return True


def validate_business_ids(
    action_type: str,
    args: dict[str, Any],
    *,
    material_id: str,
    master: MockMasterData,
    states: dict[str, MaterialState],
) -> None:
    """业务 ID 必须来自 master_data 或已观察 payload（说明书 §6.6 第 9 条）。"""
    if args.get("material_id") != material_id:
        raise ArgsBuildError("material_id 与任务物料不一致")
    if not _ids_in_master(action_type, args, master):
        raise ArgsBuildError("业务 ID 不在主数据中")

    if action_type == "cross_warehouse_transfer":
        wms = system_payload(states, "WMS")
        other_qty = as_float(wms.get("other_warehouse_qty"))
        if as_float(args.get("qty")) > other_qty:
            raise ArgsBuildError("调拨数量超过其他仓可调拨量")
    if action_type == "expedite_wip":
        mes = system_payload(states, "MES")
        if str(args.get("work_order_id")) != str(mes.get("work_order_id")):
            raise ArgsBuildError("工单号与 MES 观察值不一致")
    if action_type == "escalate_supplier":
        srm = system_payload(states, "SRM")
        if str(args.get("po_id")) != str(srm.get("po_id")):
            raise ArgsBuildError("采购单号与 SRM 观察值不一致")


def values_equal(left: Any, right: Any) -> bool:
    """宽松比较：数值按 float，日期按 UTC 时刻，其余按字符串。"""
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return float(left) == float(right)
    try:
        return abs((parse_time_value(str(left)) - parse_time_value(str(right))).total_seconds()) < 1
    except Exception:
        return str(left) == str(right)
