"""ERP 适配器：齐套状态与账面可用量（说明书 §6.2 / §7.2）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.adapters.base import BaseAdapter


class ErpAdapter(BaseAdapter):
    """读取 `mock_data/erp.json`，映射为 ERP payload（§6.2）。"""

    system = "ERP"
    mock_filename = "erp.json"
    # ERP payload 不包含相对时间字段
    time_fields = ()

    def _normalize_payload(self, raw: dict[str, Any], anchor: datetime) -> dict[str, Any]:
        """去掉 material_id / as_of，保留齐套与账面条目字段。"""
        return self._strip_metadata(raw, anchor)
