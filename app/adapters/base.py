"""Mock 系统适配器基类与故障注入（说明书 §6.2 / §7.1 / §7.2）。

设计要点：
- 4 个系统适配器共享 `get_state(material_id)` 流程：读取 `mock_data/*.json` →
  解析相对时间 → 规整 payload → 计算 `as_of` 与 `source_status`；
- `payload` 去掉 `material_id`/`as_of`，`raw` 保留原始 JSON（含 `as_of`），
  `as_of` 的唯一权威是 `MaterialState.as_of`（§6.2）；
- 物料不存在（或 mock 文件不可用）时返回 `source_status=missing` 的空状态，供上层降级；
- `set_simulation(system, mode)` 提供 timeout / error 故障注入，仅供测试与降级演示，
  **不修改 mock JSON**（§7.4 / §16 反模式）。
"""

from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar, Literal

from app.config import CONFIG, MOCK_DIR
from app.models.domain import MaterialState, SourceStatus
from app.utils.timeutils import is_stale, iso, now_utc, parse_time_value

UTC = timezone.utc

# 故障注入模式：None（正常）/ "timeout"（挂起直到被工具超时打断）/ "error"（直接抛错）
SimulationMode = Literal["timeout", "error"]

# 关闭 mock_dynamic_as_of 时使用的固定基准时间（与说明书 §13 示例 Trace 对齐）
FIXED_AS_OF_BASE = datetime(2026, 11, 20, 9, 0, 0, tzinfo=UTC)

# 模拟超时的默认挂起时长（秒），必须大于所有工具 timeout_sec，确保触发 asyncio.wait_for
DEFAULT_SIMULATION_TIMEOUT_SEC = 30.0

_SIMULATIONS: dict[str, SimulationMode] = {}
_SIMULATION_DELAYS: dict[str, float] = {}


def _sim_key(system: str) -> str:
    """系统名归一化（大小写、空白不敏感）。"""
    return str(system).strip().upper()


def set_simulation(system: str, mode: SimulationMode | None, *, delay_sec: float | None = None) -> None:
    """注入 / 清除某个系统的模拟故障（说明书 §7.1 降级演示）。

    Args:
        system: 系统名，如 "WMS" / "wms"（大小写不敏感）。
        mode: None 表示恢复正常；"timeout" 表示挂起直至被工具超时打断；
            "error" 表示直接抛 `RuntimeError`。
        delay_sec: 仅 "timeout" 模式生效，挂起时长（秒），默认 30 秒；
            工具层可用 `ToolContext.tool_timeout_override` 缩短等待。
    """
    key = _sim_key(system)
    if mode is None:
        _SIMULATIONS.pop(key, None)
        _SIMULATION_DELAYS.pop(key, None)
        return
    if mode == "timeout":
        _SIMULATIONS[key] = "timeout"
        _SIMULATION_DELAYS[key] = float(delay_sec) if delay_sec is not None else DEFAULT_SIMULATION_TIMEOUT_SEC
        return
    if mode == "error":
        _SIMULATIONS[key] = "error"
        _SIMULATION_DELAYS.pop(key, None)
        return
    raise ValueError(f"不支持的模拟故障模式: {mode!r}（可选 None / 'timeout' / 'error'）")


def get_simulation(system: str) -> SimulationMode | None:
    """读取某个系统当前生效的模拟故障模式。"""
    return _SIMULATIONS.get(_sim_key(system))


def clear_simulations(system: str | None = None) -> None:
    """清除全部（或单个系统）的模拟故障注入，测试用。"""
    if system is None:
        _SIMULATIONS.clear()
        _SIMULATION_DELAYS.clear()
        return
    key = _sim_key(system)
    _SIMULATIONS.pop(key, None)
    _SIMULATION_DELAYS.pop(key, None)


class BaseAdapter(ABC):
    """所有 mock 系统适配器的基类。

    子类只需要声明 `system` / `mock_filename` / 时间字段，并实现 payload 规整钩子。
    """

    system: ClassVar[str] = ""
    mock_filename: ClassVar[str] = ""
    # 需要把相对时间表达式解析成 UTC ISO-8601 字符串的 payload 字段
    time_fields: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        *,
        mock_path: str | Path | None = None,
        ttl_sec: int | None = None,
        dynamic_as_of: bool | None = None,
    ) -> None:
        if not self.system or not self.mock_filename:
            raise TypeError("BaseAdapter 是抽象基类，请使用具体系统适配器")
        self._mock_path: Path = Path(mock_path) if mock_path is not None else MOCK_DIR / self.mock_filename
        self._ttl_sec = ttl_sec
        self._dynamic_as_of = dynamic_as_of

    # ------------------------------------------------------------------ #
    # 配置（允许测试显式覆盖，默认读全局 CONFIG）
    # ------------------------------------------------------------------ #
    @property
    def ttl_sec(self) -> int:
        """数据新鲜度 TTL（秒）。"""
        return int(CONFIG["data_ttl_sec"] if self._ttl_sec is None else self._ttl_sec)

    @property
    def dynamic_as_of(self) -> bool:
        """是否把 mock 中的相对 as_of 锚定到当前 UTC。"""
        return bool(CONFIG["mock_dynamic_as_of"] if self._dynamic_as_of is None else self._dynamic_as_of)

    # ------------------------------------------------------------------ #
    # 对外主流程
    # ------------------------------------------------------------------ #
    async def get_state(self, material_id: str) -> MaterialState:
        """查询单个物料在某系统中的当前状态（§7.1 适配器接口）。

        物料不存在时返回 `source_status=missing`、`payload={}`、`raw={}` 的降级状态，
        不抛异常，避免单系统故障阻塞主流程。
        """
        await self._raise_if_simulated()
        anchor = now_utc()

        raw_all = self._load_mock()
        raw = raw_all.get(material_id)
        if not isinstance(raw, dict):
            return MaterialState(
                material_id=material_id,
                system=self.system,
                as_of=anchor,
                source_status=SourceStatus.MISSING,
                payload={},
                raw={},
            )

        as_of = self._resolve_as_of(raw.get("as_of"), anchor)
        payload = self._normalize_payload(raw, anchor)
        return MaterialState(
            material_id=material_id,
            system=self.system,
            as_of=as_of,
            source_status=self._calc_source_status(as_of, self.ttl_sec),
            payload=payload,
            raw=dict(raw),
        )

    # ------------------------------------------------------------------ #
    # 子类扩展点
    # ------------------------------------------------------------------ #
    @abstractmethod
    def _normalize_payload(self, raw: dict[str, Any], anchor: datetime) -> dict[str, Any]:
        """把 mock 原始字段规整为业务 payload（不含 material_id / as_of）。"""

    # ------------------------------------------------------------------ #
    # 通用工具方法（对应说明书 §7.1 的 _calc_source_status / _resolve_time_expr）
    # ------------------------------------------------------------------ #
    def _calc_source_status(self, as_of: datetime, ttl_sec: int) -> SourceStatus:
        """按 TTL 计算数据新鲜度：未超时为 fresh，超时为 stale。"""
        return SourceStatus.STALE if is_stale(as_of, ttl_sec) else SourceStatus.FRESH

    def _resolve_time_expr(self, expr: str, *, base: datetime | None = None) -> datetime:
        """解析相对时间表达式（`now` / `now+2d` / `now-30m`）或 ISO-8601。"""
        return parse_time_value(expr, base=base)

    def _strip_metadata(self, raw: dict[str, Any], anchor: datetime) -> dict[str, Any]:
        """去掉 material_id / as_of，并把 time_fields 解析为 UTC ISO 字符串。"""
        payload: dict[str, Any] = {}
        for key, value in raw.items():
            if key in ("material_id", "as_of"):
                continue
            if key in self.time_fields and isinstance(value, str):
                payload[key] = iso(parse_time_value(value, base=anchor))
            else:
                payload[key] = value
        return payload

    # ------------------------------------------------------------------ #
    # 内部实现
    # ------------------------------------------------------------------ #
    def _load_mock(self) -> dict[str, Any]:
        """读取 mock JSON；文件缺失或损坏时按“无数据”降级。"""
        try:
            with self._mock_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _resolve_as_of(self, raw_as_of: Any, anchor: datetime) -> datetime:
        """解析 mock 的 as_of；动态模式下相对表达式锚定当前 UTC。"""
        if raw_as_of is None:
            return anchor
        base = anchor if self.dynamic_as_of else FIXED_AS_OF_BASE
        try:
            return parse_time_value(raw_as_of, base=base)
        except (ValueError, TypeError):
            # as_of 字段损坏时退化为当前时间，避免整个适配器不可用
            return anchor

    async def _raise_if_simulated(self) -> None:
        """按注入的模拟故障挂起（timeout）或抛错（error）。"""
        mode = get_simulation(self.system)
        if mode is None:
            return
        if mode == "timeout":
            delay = _SIMULATION_DELAYS.get(_sim_key(self.system), DEFAULT_SIMULATION_TIMEOUT_SEC)
            await asyncio.sleep(delay)
            raise asyncio.TimeoutError(f"{self.system} 模拟调用超时")
        raise RuntimeError(f"{self.system} 模拟调用失败")
