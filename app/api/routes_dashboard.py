"""状态看板 API：四系统卡片 + 数据新鲜度 + 矛盾摘要（说明书 §10.3 / §12.3）。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.agent import runtime
from app.agent.nodes.cross_validate import cross_validate_conflicts
from app.agent.nodes.detect_conflict import detect_conflicts
from app.api.serializers import conflict_view, material_state_view
from app.config import CONFIG
from app.gateway.executor import execute_tool
from app.models.domain import MaterialState, SourceStatus
from app.utils.timeutils import now_utc

router = APIRouter(prefix="/dashboard", tags=["dashboard"])

_READ_TOOLS: list[tuple[str, str]] = [
    ("erp.get_kit_status", "ERP"),
    ("wms.get_physical_stock", "WMS"),
    ("mes.get_wip_status", "MES"),
    ("srm.get_lead_time", "SRM"),
]

_RESERVED_KEYS = {"material_id", "system", "as_of", "source_status", "raw"}


async def read_states(material_id: str) -> dict[str, MaterialState]:
    """通过 Tool Gateway 读取四系统状态（看板与 Agent 共用同一通道）。"""
    from app.utils.timeutils import parse_time_value

    ctx = runtime.create_context(f"dashboard-{material_id}")
    tool_ctx = ctx.tool_context(caller="api.dashboard")
    states: dict[str, MaterialState] = {}
    for tool_name, system in _READ_TOOLS:
        try:
            result = await execute_tool(tool_name, {"material_id": material_id}, tool_ctx)
            payload = {key: value for key, value in result.items() if key not in _RESERVED_KEYS}
            states[system] = MaterialState(
                material_id=result.get("material_id", material_id),
                system=system,
                as_of=parse_time_value(result.get("as_of") or now_utc()),
                source_status=SourceStatus(result.get("source_status") or "fresh"),
                payload=payload,
                raw=result,
            )
        except Exception as exc:
            states[system] = MaterialState(
                material_id=material_id,
                system=system,
                as_of=now_utc(),
                source_status=SourceStatus.MISSING,
                payload={},
                raw={"error": str(exc)},
            )
    return states


@router.get("/{material_id}")
async def dashboard(material_id: str) -> dict[str, Any]:
    states = await read_states(material_id)
    conflicts = detect_conflicts(
        states,
        material_id=material_id,
        data_ttl_sec=int(CONFIG["data_ttl_sec"]),
    )
    conflicts = cross_validate_conflicts(conflicts, states)
    return {
        "material_id": material_id,
        "generated_at": now_utc().isoformat(),
        "systems": {system: material_state_view(state) for system, state in states.items()},
        "conflicts": [conflict_view(conflict) for conflict in conflicts],
        "conflict_count": len(conflicts),
    }
