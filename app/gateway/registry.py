"""工具注册表：10 个工具函数 + 读写语义（说明书 §6.3 / §7.4 / §8.1）。

约定（其他模块依赖，不要改签名）：
- 工具函数签名：`async def fn(args: dict, ctx: ToolContext, idempotency_key: str) -> dict`；
- `TOOLS: dict[str, tuple[ToolSpec, ToolFn]]` 按名称注册全部 10 个工具，`get_tool(name)` 取用；
- 读工具：经 adapter 读取 mock 状态，再叠加 `mock_store.MOCK_OVERRIDES`（看到写后的新值），
  返回扁平 dict：`material_id/system/as_of/source_status` + 业务字段；
- 写工具：返回 `ok` + 业务 ID + `new_*`（`new_*` 是叠加 overrides 后的最新值），
  把新值写入 `MOCK_OVERRIDES`（**不修改 mock JSON**），并按幂等键缓存结果；
- 参数与主数据/当前状态不匹配（mismatch）时抛 `ConflictError`，由 executor 记 `fail` 审计。

MISSING 降级：物料在某系统不存在时，读工具只返回 4 个基础字段（output_schema 只强制
`material_id`），业务字段缺失即表示“该来源不可用”，由规则层决定是否需要人工复核。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Registers the ten tools and applies in-process mock overrides
# - so reads observe previous mock writes within one session.
# --------------------------------------------------------------------------- #

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from app.adapters.base import BaseAdapter
from app.adapters.erp_adapter import ErpAdapter
from app.adapters.mes_adapter import MesAdapter
from app.adapters.srm_adapter import SrmAdapter
from app.adapters.wms_adapter import WmsAdapter
from app.errors import ConflictError, ToolNotFound
from app.gateway import mock_store
from app.models.domain import MaterialState
from app.models.master_data import MockMasterData, load_master_data
from app.models.tools import TOOL_SPECS, ToolSpec
from app.utils.timeutils import TimeExprError, iso, parse_time_value

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查，避免与 executor 形成运行时循环导入
    from app.gateway.executor import ToolContext

# ctx 的真实类型是 ToolContext；这里用 Any 让 registry 不反向依赖 executor
ToolFn = Callable[[dict[str, Any], Any, str], Awaitable[dict[str, Any]]]
ToolEntry = tuple[ToolSpec, ToolFn]

# --------------------------------------------------------------------------- #
# 单例适配器与主数据（进程级只读）
# --------------------------------------------------------------------------- #
_ERP = ErpAdapter()
_WMS = WmsAdapter()
_MES = MesAdapter()
_SRM = SrmAdapter()

_MASTER_DATA: MockMasterData | None = None

# 读工具公共基础字段
_BASE_FIELDS: tuple[str, ...] = ("material_id", "system", "as_of", "source_status")


def _master() -> MockMasterData:
    """懒加载主数据（业务 ID 唯一来源，§7.3）。"""
    global _MASTER_DATA
    if _MASTER_DATA is None:
        _MASTER_DATA = load_master_data()
    return _MASTER_DATA


# --------------------------------------------------------------------------- #
# 数值 / 时间辅助
# --------------------------------------------------------------------------- #
def _num(value: Any) -> float:
    """转 float；无法转换时按 0 处理（用于缺失来源降级）。"""
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _clean_number(value: float) -> int | float:
    """整数值输出 int，否则保留 float，避免示例 Trace 出现 40.0。"""
    number = float(value)
    return int(number) if number.is_integer() else number


def _parse_time_arg(value: Any, field: str) -> datetime:
    """解析写操作的时间入参（ISO-8601 或 now±Nd 表达式），非法时抛 ConflictError。"""
    try:
        return parse_time_value(value)
    except (TimeExprError, ValueError, TypeError) as exc:
        raise ConflictError(f"{field} 不是合法时间: {value!r}") from exc


# --------------------------------------------------------------------------- #
# 读工具公共实现
# --------------------------------------------------------------------------- #
async def _read_flat(adapter: BaseAdapter, args: dict[str, Any]) -> dict[str, Any]:
    """读取单个物料状态并叠加 overrides，返回扁平 dict。"""
    material_id = str(args.get("material_id", ""))
    state: MaterialState = await adapter.get_state(material_id)
    payload = mock_store.apply_overrides(material_id, state.system, state.payload)
    flat: dict[str, Any] = {
        "material_id": state.material_id,
        "system": state.system,
        "as_of": iso(state.as_of),
        "source_status": state.source_status.value,
    }
    # MISSING 时 payload 为空（可能只有 overrides），不伪造业务字段
    flat.update(payload)
    return flat


async def _read_payload(adapter: BaseAdapter, material_id: str) -> dict[str, Any]:
    """读 adapter payload 并叠加 overrides（写工具计算 `new_*` 用）。"""
    state = await adapter.get_state(material_id)
    return mock_store.apply_overrides(material_id, state.system, state.payload)


def _pick(result: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    """只保留指定字段（字段不存在则省略，兼容 MISSING 降级）。"""
    return {name: result[name] for name in fields if name in result}


# --------------------------------------------------------------------------- #
# 读工具（6 个，全部经 executor 调用，禁止 Agent 直连 adapter）
# --------------------------------------------------------------------------- #
async def erp_get_kit_status(args: dict[str, Any], ctx: Any, idempotency_key: str) -> dict[str, Any]:
    """ERP 齐套状态与账面可用量（只读）。"""
    return await _read_flat(_ERP, args)


async def wms_get_physical_stock(args: dict[str, Any], ctx: Any, idempotency_key: str) -> dict[str, Any]:
    """WMS 实物可拣量、收货待上架、冻结与过期量（只读）。"""
    return await _read_flat(_WMS, args)


async def mes_get_wip_status(args: dict[str, Any], ctx: Any, idempotency_key: str) -> dict[str, Any]:
    """MES 在制状态与预计完工时间（只读）。"""
    return await _read_flat(_MES, args)


async def srm_get_lead_time(args: dict[str, Any], ctx: Any, idempotency_key: str) -> dict[str, Any]:
    """SRM 供应商交期与确认状态（只读）。"""
    return await _read_flat(_SRM, args)


async def wms_get_receiving_status(args: dict[str, Any], ctx: Any, idempotency_key: str) -> dict[str, Any]:
    """WMS 收货区待上架核查（只读，辅助核查 action_type=check_wms_receiving）。"""
    result = await _read_flat(_WMS, args)
    return _pick(result, _BASE_FIELDS + ("receiving_pending", "expected_shelving_time"))


async def wms_get_quality_status(args: dict[str, Any], ctx: Any, idempotency_key: str) -> dict[str, Any]:
    """WMS 质检冻结/过期批次核查（只读，辅助核查 action_type=check_wms_quality）。

    mock JSON 未提供批次明细时，从 `quality_frozen` / `expired_qty` 汇总量派生批次摘要，
    避免凭空编造 batch_id。
    """
    result = await _read_flat(_WMS, args)
    details = result.get("batch_details")
    if not isinstance(details, list) or not details:
        derived: list[dict[str, Any]] = []
        frozen = _num(result.get("quality_frozen"))
        expired = _num(result.get("expired_qty"))
        if frozen:
            derived.append({"batch_status": "quality_frozen", "qty": _clean_number(frozen)})
        if expired:
            derived.append({"batch_status": "expired", "qty": _clean_number(expired)})
        details = derived

    picked = _pick(result, _BASE_FIELDS + ("quality_frozen", "expired_qty"))
    picked["batch_details"] = details
    return picked


# --------------------------------------------------------------------------- #
# 写工具（4 个）：返回 ok + 业务 ID + new_*，写 overrides、按幂等键缓存
# --------------------------------------------------------------------------- #
async def wms_transfer_stock(args: dict[str, Any], ctx: Any, idempotency_key: str) -> dict[str, Any]:
    """跨仓调拨（写操作，需审批）。

    校验主数据仓库映射与可调拨量；成功后 `WMS.physical_available` 增加 qty、
    `WMS.other_warehouse_qty` 减少 qty，`new_*` 取叠加后的最新值（多次调拨可累加）。
    """
    cached = mock_store.get_idempotent_result(idempotency_key)
    if cached is not None:
        return cached

    material_id = str(args["material_id"])
    from_warehouse = str(args["from_warehouse"])
    to_warehouse = str(args["to_warehouse"])
    qty = _num(args.get("qty"))
    if qty <= 0:
        raise ConflictError(f"调拨数量必须为正数: qty={args.get('qty')!r}")
    if from_warehouse == to_warehouse:
        raise ConflictError("调出仓与调入仓不能相同")

    master = _master()
    if from_warehouse not in master.available_warehouses(material_id):
        raise ConflictError(f"调出仓 {from_warehouse} 不在 {material_id} 的可调拨仓列表")
    if to_warehouse != master.main_warehouse(material_id):
        raise ConflictError(f"调入仓 {to_warehouse} 不是 {material_id} 的主仓")

    current = await _read_payload(_WMS, material_id)
    old_physical = _num(current.get("physical_available"))
    old_other = _num(current.get("other_warehouse_qty"))
    if qty > old_other:
        raise ConflictError(
            f"其他仓可调拨量不足: 需要 {_clean_number(qty)}，可调拨 {_clean_number(old_other)}"
        )

    new_physical = old_physical + qty
    new_other = old_other - qty
    transfer_id = mock_store.next_id("TR")
    mock_store.record_overrides(
        material_id,
        "WMS",
        {
            "physical_available": _clean_number(new_physical),
            "other_warehouse_qty": _clean_number(new_other),
        },
    )
    result: dict[str, Any] = {
        "ok": True,
        "trace_id": ctx.trace_id,
        "transfer_id": transfer_id,
        "new_physical_available": _clean_number(new_physical),
        "new_other_warehouse_qty": _clean_number(new_other),
    }
    return mock_store.remember_idempotent_result(idempotency_key, result)


async def mes_expedite_order(args: dict[str, Any], ctx: Any, idempotency_key: str) -> dict[str, Any]:
    """MES 在制工单催办/提前完工（写操作，需审批）。

    工单号必须与 MES 当前在制工单一致，否则视为 mismatch 抛 `ConflictError`；
    成功后更新 `MES.expected_completion` 覆盖值。
    """
    cached = mock_store.get_idempotent_result(idempotency_key)
    if cached is not None:
        return cached

    material_id = str(args["material_id"])
    work_order_id = str(args["work_order_id"])
    state = await _MES.get_state(material_id)
    current = mock_store.apply_overrides(material_id, "MES", state.payload)
    known_work_order = current.get("work_order_id")
    if known_work_order and str(known_work_order) != work_order_id:
        raise ConflictError(
            f"工单不匹配: 物料 {material_id} 当前在制工单为 {known_work_order}，入参为 {work_order_id}"
        )

    new_completion = _parse_time_arg(args["new_expected_completion"], "new_expected_completion")
    new_completion_iso = iso(new_completion)
    mock_store.record_overrides(material_id, "MES", {"expected_completion": new_completion_iso})
    result: dict[str, Any] = {
        "ok": True,
        "trace_id": ctx.trace_id,
        "work_order_id": work_order_id,
        "new_expected_completion": new_completion_iso,
    }
    return mock_store.remember_idempotent_result(idempotency_key, result)


async def srm_send_escalation(args: dict[str, Any], ctx: Any, idempotency_key: str) -> dict[str, Any]:
    """向 SRM 供应商发起交期催办（写操作，需审批）。

    采购单号、供应商、物料必须与主数据一致，否则抛 `ConflictError`；
    `new_promised_date` 取目标日期与当前承诺日期的较早者，成功后更新 `SRM.promised_date`。
    """
    cached = mock_store.get_idempotent_result(idempotency_key)
    if cached is not None:
        return cached

    po_id = str(args["po_id"])
    supplier_id = str(args["supplier_id"])
    material_id = str(args["material_id"])
    master = _master()
    purchase_order = master.purchase_order(po_id)
    if purchase_order is None:
        raise ConflictError(f"采购单不存在: {po_id}")
    if purchase_order.get("material_id") != material_id:
        raise ConflictError(f"采购单 {po_id} 对应物料为 {purchase_order.get('material_id')}，与入参 {material_id} 不一致")
    if purchase_order.get("supplier_id") != supplier_id:
        raise ConflictError(
            f"采购单 {po_id} 对应供应商为 {purchase_order.get('supplier_id')}，与入参 {supplier_id} 不一致"
        )

    state = await _SRM.get_state(material_id)
    current = mock_store.apply_overrides(material_id, "SRM", state.payload)
    target = _parse_time_arg(args["target_date"], "target_date")
    promised_raw = current.get("promised_date")
    if promised_raw:
        try:
            promised = parse_time_value(promised_raw)
        except (TimeExprError, ValueError, TypeError):
            promised = target
    else:
        promised = target
    new_promised_iso = iso(min(target, promised))

    mock_store.record_overrides(
        material_id,
        "SRM",
        {"promised_date": new_promised_iso, "supplier_confirm_status": "pending"},
    )
    escalation_id = mock_store.next_id("ESC")
    result: dict[str, Any] = {
        "ok": True,
        "trace_id": ctx.trace_id,
        "escalation_id": escalation_id,
        "new_promised_date": new_promised_iso,
    }
    return mock_store.remember_idempotent_result(idempotency_key, result)


async def erp_adjust_schedule(args: dict[str, Any], ctx: Any, idempotency_key: str) -> dict[str, Any]:
    """调整 ERP 排产日期（写操作，需审批）。

    订单必须存在、物料一致且 status=planned，否则抛 `ConflictError`；
    排产结果写入 `mock_store.ORDER_OVERRIDES`（ERP 物料 payload 无排产字段）。
    """
    cached = mock_store.get_idempotent_result(idempotency_key)
    if cached is not None:
        return cached

    order_id = str(args["order_id"])
    material_id = str(args["material_id"])
    master = _master()
    order = master.orders.get(order_id)
    if order is None:
        raise ConflictError(f"订单不存在: {order_id}")
    if order.get("material_id") != material_id:
        raise ConflictError(f"订单 {order_id} 对应物料为 {order.get('material_id')}，与入参 {material_id} 不一致")
    if order.get("status") != "planned":
        raise ConflictError(f"订单 {order_id} 状态不是 planned（当前 {order.get('status')!r}）")

    new_schedule = _parse_time_arg(args["new_schedule_date"], "new_schedule_date")
    new_schedule_iso = iso(new_schedule)
    mock_store.record_order_override(order_id, new_schedule_iso)
    schedule_id = mock_store.next_id("SCH")
    result: dict[str, Any] = {
        "ok": True,
        "trace_id": ctx.trace_id,
        "schedule_id": schedule_id,
        "new_schedule_date": new_schedule_iso,
    }
    return mock_store.remember_idempotent_result(idempotency_key, result)


# --------------------------------------------------------------------------- #
# 注册表
# --------------------------------------------------------------------------- #
TOOLS: dict[str, ToolEntry] = {
    "erp.get_kit_status": (TOOL_SPECS["erp.get_kit_status"], erp_get_kit_status),
    "wms.get_physical_stock": (TOOL_SPECS["wms.get_physical_stock"], wms_get_physical_stock),
    "mes.get_wip_status": (TOOL_SPECS["mes.get_wip_status"], mes_get_wip_status),
    "srm.get_lead_time": (TOOL_SPECS["srm.get_lead_time"], srm_get_lead_time),
    "wms.get_receiving_status": (TOOL_SPECS["wms.get_receiving_status"], wms_get_receiving_status),
    "wms.get_quality_status": (TOOL_SPECS["wms.get_quality_status"], wms_get_quality_status),
    "mes.expedite_order": (TOOL_SPECS["mes.expedite_order"], mes_expedite_order),
    "srm.send_escalation": (TOOL_SPECS["srm.send_escalation"], srm_send_escalation),
    "wms.transfer_stock": (TOOL_SPECS["wms.transfer_stock"], wms_transfer_stock),
    "erp.adjust_schedule": (TOOL_SPECS["erp.adjust_schedule"], erp_adjust_schedule),
}


def get_tool(name: str) -> ToolEntry:
    """按名称取 `(ToolSpec, 工具函数)`；不存在时抛 `ToolNotFound`。"""
    entry = TOOLS.get(name)
    if entry is None:
        raise ToolNotFound(name)
    return entry


def validate_registry() -> None:
    """校验注册表与 `TOOL_SPECS` 完全一致（启动/测试期契约自检，§8.1）。"""
    missing = sorted(set(TOOL_SPECS) - set(TOOLS))
    extra = sorted(set(TOOLS) - set(TOOL_SPECS))
    if missing or extra:
        raise RuntimeError(f"工具注册表与 TOOL_SPECS 不一致: missing={missing} extra={extra}")
