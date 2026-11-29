"""主数据契约与加载（说明书 §6.1 / §7.3）。

写操作的业务 ID（仓库、订单、采购单、供应商、物料-仓库映射）必须来自主数据，
LLM 与规则都不得编造；`args_builder` 也只从主数据取 ID。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Master data is the only source of business identifiers
# - (warehouses, orders, purchase orders, suppliers).
# --------------------------------------------------------------------------- #

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.config import MOCK_DIR
from app.utils.timeutils import parse_time_value


class MockMasterData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    warehouses: dict[str, dict] = Field(default_factory=dict)
    orders: dict[str, dict] = Field(default_factory=dict)
    purchase_orders: dict[str, dict] = Field(default_factory=dict)
    suppliers: dict[str, dict] = Field(default_factory=dict)
    material_warehouse: dict[str, dict] = Field(default_factory=dict)

    # ---- 查询辅助 ----
    def main_warehouse(self, material_id: str) -> str | None:
        entry = self.material_warehouse.get(material_id) or {}
        warehouse = entry.get("main_warehouse")
        return warehouse if warehouse in self.warehouses else None

    def available_warehouses(self, material_id: str) -> list[str]:
        entry = self.material_warehouse.get(material_id) or {}
        return [w for w in entry.get("available_warehouses", []) if w in self.warehouses]

    def planned_orders(self, material_id: str) -> list[tuple[str, dict]]:
        return [
            (order_id, order)
            for order_id, order in self.orders.items()
            if order.get("material_id") == material_id and order.get("status") == "planned"
        ]

    def earliest_planned_order(self, material_id: str) -> tuple[str, dict] | None:
        """material_id 匹配且 status=planned 的最早 due_date 订单（9.4.1 delay_schedule）。"""
        candidates = self.planned_orders(material_id)
        if not candidates:
            return None
        return min(candidates, key=lambda item: parse_time_value(item[1]["due_date"]))

    def purchase_order(self, po_id: str) -> dict | None:
        return self.purchase_orders.get(po_id)

    def supplier_of(self, po_id: str) -> str | None:
        po = self.purchase_orders.get(po_id) or {}
        supplier_id = po.get("supplier_id")
        return supplier_id if supplier_id in self.suppliers else None


def load_master_data(path: str | Path | None = None) -> MockMasterData:
    """从 `mock_data/master_data.json` 加载主数据。"""
    target = Path(path) if path is not None else MOCK_DIR / "master_data.json"
    with target.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return MockMasterData.model_validate(raw)


def resolve_master_date(master: MockMasterData, order_id: str, *, base: datetime | None = None) -> datetime:
    """解析订单 due_date（支持相对时间表达式）。"""
    order = master.orders[order_id]
    return parse_time_value(order["due_date"], base=base)


def as_json_dict(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json")
