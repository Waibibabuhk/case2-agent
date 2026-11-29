"""工具契约与 action_type 白名单（说明书 §6.3 / §8.1 / §9.4）。

两个唯一真相来源：
1. `TOOL_SPECS`：10 个工具的输入/输出 schema、读写标记、权限、超时；
2. `ACTION_TYPES`：action_type → tool_name/read_only/risk/requires_approval 的映射。

`app.config.validate_startup_config()` 会在启动时校验两者与 `allowed_write_tools` 完全一致。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Tool specifications and the single action-type whitelist.
# - Write tools and read-only tools are distinguished here.
# --------------------------------------------------------------------------- #

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

# --------------------------------------------------------------------------- #
# JSON Schema 片段
# --------------------------------------------------------------------------- #


def _obj(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": True,
    }
    if required:
        schema["required"] = required
    return schema


_STR = {"type": "string"}
_NUM = {"type": "number"}
_BOOL = {"type": "boolean"}

_MATERIAL_INPUT = _obj({"material_id": _STR}, ["material_id"])

_READ_STATE_OUTPUT = _obj(
    {
        "material_id": _STR,
        "system": _STR,
        "as_of": _STR,
        "source_status": _STR,
    },
    ["material_id"],
)


class ToolSpec(BaseModel):
    """工具元数据 + schema。"""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    read_only: bool
    required_permission: str
    timeout_sec: int = 10
    idempotent: bool = False
    action_type: str | None = None


class ActionTypeSpec(BaseModel):
    """action_type 白名单（说明书 §9.4）。"""

    model_config = ConfigDict(extra="forbid")

    action_type: str
    tool_name: str | None
    read_only: bool | None
    permission: str | None
    risk_level: str | None
    requires_approval: bool
    layer: Literal["primary", "auxiliary", "manual"]
    description: str


# --------------------------------------------------------------------------- #
# 10 个工具
# --------------------------------------------------------------------------- #

TOOL_SPECS: dict[str, ToolSpec] = {
    "erp.get_kit_status": ToolSpec(
        name="erp.get_kit_status",
        description="查询指定物料在 ERP 中的齐套状态与账面可用量（只读）",
        input_schema=_MATERIAL_INPUT,
        output_schema=_obj(
            {
                "material_id": _STR,
                "kit_ready": _BOOL,
                "available_qty": _NUM,
                "planned_available": _NUM,
                "in_transit": _NUM,
                "in_production": _NUM,
                "reserved": _NUM,
            },
            ["material_id"],
        ),
        read_only=True,
        required_permission="erp:read",
    ),
    "wms.get_physical_stock": ToolSpec(
        name="wms.get_physical_stock",
        description="查询指定物料在 WMS 的实物可拣量、收货待上架、冻结与过期量（只读）",
        input_schema=_MATERIAL_INPUT,
        output_schema=_obj(
            {
                "material_id": _STR,
                "physical_available": _NUM,
                "receiving_pending": _NUM,
                "quality_frozen": _NUM,
                "expired_qty": _NUM,
                "reserved": _NUM,
                "other_warehouse_qty": _NUM,
            },
            ["material_id"],
        ),
        read_only=True,
        required_permission="wms:read",
    ),
    "mes.get_wip_status": ToolSpec(
        name="mes.get_wip_status",
        description="查询指定物料在 MES 的在制状态与预计完工时间（只读）",
        input_schema=_MATERIAL_INPUT,
        output_schema=_obj(
            {
                "material_id": _STR,
                "wip_status": _STR,
                "wip_qty": _NUM,
                "work_order_id": _STR,
                "expected_completion": _STR,
            },
            ["material_id"],
        ),
        read_only=True,
        required_permission="mes:read",
    ),
    "srm.get_lead_time": ToolSpec(
        name="srm.get_lead_time",
        description="查询指定物料在 SRM 的供应商交期与确认状态（只读）",
        input_schema=_MATERIAL_INPUT,
        output_schema=_obj(
            {
                "material_id": _STR,
                "lead_time_delayed": _BOOL,
                "original_date": _STR,
                "promised_date": _STR,
                "supplier_confirm_status": _STR,
                "po_id": _STR,
            },
            ["material_id"],
        ),
        read_only=True,
        required_permission="srm:read",
    ),
    "wms.get_receiving_status": ToolSpec(
        name="wms.get_receiving_status",
        description="核查 WMS 收货区待上架明细与预计上架时间（只读，辅助核查）",
        input_schema=_MATERIAL_INPUT,
        output_schema=_obj(
            {
                "material_id": _STR,
                "receiving_pending": _NUM,
                "expected_shelving_time": _STR,
            },
            ["material_id"],
        ),
        read_only=True,
        required_permission="wms:read",
        action_type="check_wms_receiving",
    ),
    "wms.get_quality_status": ToolSpec(
        name="wms.get_quality_status",
        description="核查 WMS 质检冻结/过期批次明细（只读，辅助核查）",
        input_schema=_MATERIAL_INPUT,
        output_schema=_obj(
            {
                "material_id": _STR,
                "quality_frozen": _NUM,
                "expired_qty": _NUM,
                "batch_details": {"type": "array", "items": {"type": "object"}},
            },
            ["material_id"],
        ),
        read_only=True,
        required_permission="wms:read",
        action_type="check_wms_quality",
    ),
    "mes.expedite_order": ToolSpec(
        name="mes.expedite_order",
        description="MES 在制工单催办/提前完工（写操作，需审批）",
        input_schema=_obj(
            {
                "work_order_id": _STR,
                "material_id": _STR,
                "new_expected_completion": _STR,
            },
            ["work_order_id", "material_id", "new_expected_completion"],
        ),
        output_schema=_obj(
            {
                "ok": _BOOL,
                "work_order_id": _STR,
                "new_expected_completion": _STR,
                "trace_id": _STR,
            },
            ["ok"],
        ),
        read_only=False,
        required_permission="mes:write",
        idempotent=True,
        action_type="expedite_wip",
    ),
    "srm.send_escalation": ToolSpec(
        name="srm.send_escalation",
        description="向 SRM 供应商发起交期催办（写操作，需审批）",
        input_schema=_obj(
            {
                "po_id": _STR,
                "supplier_id": _STR,
                "material_id": _STR,
                "target_date": _STR,
            },
            ["po_id", "supplier_id", "material_id", "target_date"],
        ),
        output_schema=_obj(
            {
                "ok": _BOOL,
                "escalation_id": _STR,
                "new_promised_date": _STR,
                "trace_id": _STR,
            },
            ["ok"],
        ),
        read_only=False,
        required_permission="srm:write",
        idempotent=True,
        action_type="escalate_supplier",
    ),
    "wms.transfer_stock": ToolSpec(
        name="wms.transfer_stock",
        description="跨仓调拨物料（写操作，需审批）",
        input_schema=_obj(
            {
                "from_warehouse": _STR,
                "to_warehouse": _STR,
                "material_id": _STR,
                "qty": _NUM,
            },
            ["from_warehouse", "to_warehouse", "material_id", "qty"],
        ),
        output_schema=_obj(
            {
                "ok": _BOOL,
                "transfer_id": _STR,
                "new_physical_available": _NUM,
                "new_other_warehouse_qty": _NUM,
                "trace_id": _STR,
            },
            ["ok"],
        ),
        read_only=False,
        required_permission="wms:write",
        idempotent=True,
        action_type="cross_warehouse_transfer",
    ),
    "erp.adjust_schedule": ToolSpec(
        name="erp.adjust_schedule",
        description="调整 ERP 排产日期（写操作，需审批）",
        input_schema=_obj(
            {
                "order_id": _STR,
                "material_id": _STR,
                "new_schedule_date": _STR,
            },
            ["order_id", "material_id", "new_schedule_date"],
        ),
        output_schema=_obj(
            {
                "ok": _BOOL,
                "schedule_id": _STR,
                "new_schedule_date": _STR,
                "trace_id": _STR,
            },
            ["ok"],
        ),
        read_only=False,
        required_permission="erp:write",
        idempotent=True,
        action_type="delay_schedule",
    ),
}


# --------------------------------------------------------------------------- #
# action_type 白名单（说明书 §9.4）
# --------------------------------------------------------------------------- #

ACTION_TYPES: dict[str, ActionTypeSpec] = {
    "check_wms_receiving": ActionTypeSpec(
        action_type="check_wms_receiving",
        tool_name="wms.get_receiving_status",
        read_only=True,
        permission="wms:read",
        risk_level="low",
        requires_approval=False,
        layer="auxiliary",
        description="核查 WMS 收货区待上架情况",
    ),
    "check_wms_quality": ActionTypeSpec(
        action_type="check_wms_quality",
        tool_name="wms.get_quality_status",
        read_only=True,
        permission="wms:read",
        risk_level="low",
        requires_approval=False,
        layer="auxiliary",
        description="核查 WMS 质检冻结/过期批次",
    ),
    "expedite_wip": ActionTypeSpec(
        action_type="expedite_wip",
        tool_name="mes.expedite_order",
        read_only=False,
        permission="mes:write",
        risk_level="medium",
        requires_approval=True,
        layer="primary",
        description="MES 在制工单催办/提前完工",
    ),
    "escalate_supplier": ActionTypeSpec(
        action_type="escalate_supplier",
        tool_name="srm.send_escalation",
        read_only=False,
        permission="srm:write",
        risk_level="medium",
        requires_approval=True,
        layer="primary",
        description="SRM 供应商交期催办",
    ),
    "cross_warehouse_transfer": ActionTypeSpec(
        action_type="cross_warehouse_transfer",
        tool_name="wms.transfer_stock",
        read_only=False,
        permission="wms:write",
        risk_level="high",
        requires_approval=True,
        layer="primary",
        description="跨仓调拨补实物缺口",
    ),
    "delay_schedule": ActionTypeSpec(
        action_type="delay_schedule",
        tool_name="erp.adjust_schedule",
        read_only=False,
        permission="erp:write",
        risk_level="high",
        requires_approval=True,
        layer="primary",
        description="ERP 排产延后兜底",
    ),
    "manual_review": ActionTypeSpec(
        action_type="manual_review",
        tool_name=None,
        read_only=None,
        permission=None,
        risk_level=None,
        requires_approval=False,
        layer="manual",
        description="转人工复核（不调用工具、不创建写审批）",
    ),
}


def tool_spec(name: str) -> ToolSpec:
    """按名称取工具契约，不存在时抛 KeyError（由 executor 转 ToolNotFound）。"""
    return TOOL_SPECS[name]


def action_spec(action_type: str) -> ActionTypeSpec:
    """按 action_type 取白名单，不存在时抛 KeyError。"""
    return ACTION_TYPES[action_type]


def action_type_for_tool(tool_name: str) -> str | None:
    """工具 → action_type（只读基础查询工具返回 None）。"""
    for spec in ACTION_TYPES.values():
        if spec.tool_name == tool_name:
            return spec.action_type
    return None
