"""WMS 适配器：实物可拣量、收货待上架、冻结与过期量（说明书 §6.2 / §7.2）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.adapters.base import BaseAdapter


class WmsAdapter(BaseAdapter):
    """读取 `mock_data/wms.json`，映射为 WMS payload（§6.2）。"""

    system = "WMS"
    mock_filename = "wms.json"
    # 收货核查工具可能透出预计上架时间；mock JSON 当前未提供该字段，但保留解析约定
    time_fields = ("expected_shelving_time",)

    def _normalize_payload(self, raw: dict[str, Any], anchor: datetime) -> dict[str, Any]:
        """去掉 material_id / as_of，保留库存相关字段。"""
        return self._strip_metadata(raw, anchor)
