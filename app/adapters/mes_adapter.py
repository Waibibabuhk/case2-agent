"""MES 适配器：在制状态、在制量与预计完工时间（说明书 §6.2 / §7.2）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.adapters.base import BaseAdapter


class MesAdapter(BaseAdapter):
    """读取 `mock_data/mes.json`，映射为 MES payload（§6.2）。"""

    system = "MES"
    mock_filename = "mes.json"
    # 预计完工时间支持 now+2d 等相对表达式
    time_fields = ("expected_completion",)

    def _normalize_payload(self, raw: dict[str, Any], anchor: datetime) -> dict[str, Any]:
        """去掉 material_id / as_of，并把预计完工时间解析为 UTC ISO-8601。"""
        return self._strip_metadata(raw, anchor)
