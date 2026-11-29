"""演示辅助 API（非说明书 §12.3 业务路由，仅用于重复演示）。

Mock 写操作按 §7.4 在进程内保持 `MOCK_OVERRIDES` 会话一致；因此重复跑同一物料
（例如 MAT-001 先调拨 40 件）后，WMS 实物量会保持 +40，矛盾不再复现。
演示前调用 `POST /dev/reset` 可清空进程级 overrides / 幂等缓存 / ID 序列，
让剧本回到初始状态（等价于重启 API，但不必中断服务）。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.gateway import mock_store

router = APIRouter(prefix="/dev", tags=["dev"])


@router.post("/reset")
async def reset_demo_state() -> dict[str, Any]:
    """清空 Mock 会话态（overrides / 幂等结果 / ID 序列）。"""
    mock_store.reset_mock_store()
    return {"ok": True, "note": "已清空 MOCK_OVERRIDES、幂等缓存与 ID 序列；mock_data/*.json 未被修改"}
