"""进程级 Mock 写状态存储（说明书 §7.4）。

- 写操作**不修改 mock JSON**，只在进程内记录 `MOCK_OVERRIDES`；
- 读工具读 mock 后叠加 overrides，因此能“看到写后的新值”，会话内保持一致；
- 写工具按幂等键缓存 `IDEMPOTENCY_RESULTS`：同 key 重复调用返回同一结果，副作用只发生一次；
- ID 序列（TR-3001 / ESC-4001 / SCH-6001）让示例 Trace 与测试断言稳定；
- 重启进程即清空（与 §7.4 约定一致），`reset_mock_store()` 供测试隔离。
"""

from __future__ import annotations

from typing import Any, Final, Mapping

# material_id -> system -> {payload 字段: 覆盖值}
MOCK_OVERRIDES: dict[str, dict[str, dict[str, Any]]] = {}

# idempotency_key -> 写工具完整结果
IDEMPOTENCY_RESULTS: dict[str, dict[str, Any]] = {}

# order_id -> 调整后的排产时间（ERP 物料 payload 无排产字段，单独登记，供 verify/审计使用）
ORDER_OVERRIDES: dict[str, str] = {}

# 业务 ID 起始序列（说明书 §7.4 示例：TR-3001 / ESC-4001 / SCH-6001）
_ID_STARTS: Final[dict[str, int]] = {"TR": 3001, "ESC": 4001, "SCH": 6001}
_ID_SEQUENCES: dict[str, int] = {}


# --------------------------------------------------------------------------- #
# 业务 ID 序列
# --------------------------------------------------------------------------- #
def next_id(prefix: str) -> str:
    """取下一个业务 ID（如 `TR-3001`、`ESC-4001`、`SCH-6001`）。"""
    key = str(prefix).strip().upper()
    start = _ID_STARTS.get(key)
    if start is None:
        raise ValueError(f"未登记的 ID 前缀: {prefix!r}（可用: {sorted(_ID_STARTS)}）")
    current = _ID_SEQUENCES.get(key, start)
    _ID_SEQUENCES[key] = current + 1
    return f"{key}-{current}"


def reset_id_sequences() -> None:
    """把 ID 序列重置回起始值（测试用）。"""
    _ID_SEQUENCES.clear()


# --------------------------------------------------------------------------- #
# payload 覆盖值（读工具看到写后新值）
# --------------------------------------------------------------------------- #
def record_overrides(material_id: str, system: str, fields: Mapping[str, Any]) -> dict[str, Any]:
    """登记某物料在某系统的 payload 覆盖值，返回该物料-系统的最新覆盖表。"""
    per_material = MOCK_OVERRIDES.setdefault(str(material_id), {})
    per_system = per_material.setdefault(str(system).strip().upper(), {})
    per_system.update({str(key): value for key, value in fields.items()})
    return dict(per_system)


def get_overrides(material_id: str, system: str) -> dict[str, Any]:
    """读取某物料在某系统上的覆盖值（无覆盖返回空 dict）。"""
    return dict(MOCK_OVERRIDES.get(str(material_id), {}).get(str(system).strip().upper(), {}))


def apply_overrides(material_id: str, system: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """把覆盖值叠加到 adapter 读出的 payload 上（overrides 优先）。"""
    merged = dict(payload)
    merged.update(get_overrides(material_id, system))
    return merged


# --------------------------------------------------------------------------- #
# ERP 排产覆盖（物料 payload 无对应字段，单独登记）
# --------------------------------------------------------------------------- #
def record_order_override(order_id: str, new_schedule_date: str) -> None:
    """登记订单排产调整结果（`erp.adjust_schedule` 的副作用）。"""
    ORDER_OVERRIDES[str(order_id)] = str(new_schedule_date)


def get_order_override(order_id: str) -> str | None:
    """读取订单排产覆盖值。"""
    return ORDER_OVERRIDES.get(str(order_id))


# --------------------------------------------------------------------------- #
# 幂等结果
# --------------------------------------------------------------------------- #
def get_idempotent_result(idempotency_key: str) -> dict[str, Any] | None:
    """读取幂等键对应的历史结果（不存在返回 None）。"""
    cached = IDEMPOTENCY_RESULTS.get(str(idempotency_key))
    return dict(cached) if cached is not None else None


def remember_idempotent_result(idempotency_key: str, result: Mapping[str, Any]) -> dict[str, Any]:
    """登记幂等结果并返回其副本；同 key 后续调用直接复用。"""
    stored = dict(result)
    IDEMPOTENCY_RESULTS[str(idempotency_key)] = stored
    return dict(stored)


# --------------------------------------------------------------------------- #
# 测试隔离
# --------------------------------------------------------------------------- #
def reset_mock_store() -> None:
    """清空全部进程级 mock 状态（overrides / 幂等结果 / ID 序列），测试用。"""
    MOCK_OVERRIDES.clear()
    IDEMPOTENCY_RESULTS.clear()
    ORDER_OVERRIDES.clear()
    reset_id_sequences()
