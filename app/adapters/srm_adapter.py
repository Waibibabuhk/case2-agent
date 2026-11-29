"""SRM 适配器：供应商交期与确认状态（说明书 §6.2 / §7.2）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.adapters.base import BaseAdapter


class SrmAdapter(BaseAdapter):
    """读取 `mock_data/srm.json`，映射为 SRM payload（§6.2）。"""

    system = "SRM"
    mock_filename = "srm.json"
    # 原承诺交期 / 当前承诺交期支持 now+5d 等相对表达式
    time_fields = ("original_date", "promised_date")

    def _normalize_payload(self, raw: dict[str, Any], anchor: datetime) -> dict[str, Any]:
        """去掉 material_id / as_of，并把两个交期字段解析为 UTC ISO-8601。"""
        return self._strip_metadata(raw, anchor)
