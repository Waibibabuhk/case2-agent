"""时间工具：UTC 归一化 + mock 相对时间表达式解析。

说明书 §6.2：相对时间支持 `now`、`now±Nd`、`now±Nh`、`now±Nm`；
适配器解析为 UTC 写入 payload；`payload` 不保留 `as_of`；`MaterialState.as_of` 唯一权威。
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

UTC = timezone.utc

_REL_RE = re.compile(
    r"^now(?:(?P<sign>[+-])(?P<num>\d+)(?P<unit>[dhm]))?$",
    re.IGNORECASE,
)

_UNIT_MAP = {
    "d": "days",
    "h": "hours",
    "m": "minutes",
}


class TimeExprError(ValueError):
    """非法的时间表达式。"""


def now_utc() -> datetime:
    """当前 UTC 时间（带时区）。"""
    return datetime.now(UTC)


def to_utc(value: datetime) -> datetime:
    """把 datetime 归一化为 UTC；naive 时间视为 UTC。"""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def resolve_time_expr(expr: str, *, base: datetime | None = None) -> datetime:
    """解析 `now` / `now+2d` / `now-30m` 等相对表达式为 UTC datetime。"""
    if not isinstance(expr, str):
        raise TimeExprError(f"时间表达式必须是字符串: {expr!r}")
    match = _REL_RE.match(expr.strip())
    if not match:
        raise TimeExprError(f"不支持的时间表达式: {expr!r}")
    anchor = to_utc(base) if base is not None else now_utc()
    sign = match.group("sign")
    if sign is None:
        return anchor
    amount = int(match.group("num"))
    unit = match.group("unit").lower()
    if sign == "-":
        amount = -amount
    return anchor + timedelta(**{_UNIT_MAP[unit]: amount})


def parse_time_value(value: str | datetime, *, base: datetime | None = None) -> datetime:
    """解析 mock 中的时间字段：相对表达式或 ISO-8601 字符串。"""
    if isinstance(value, datetime):
        return to_utc(value)
    text = str(value).strip()
    if _REL_RE.match(text):
        return resolve_time_expr(text, base=base)
    try:
        return to_utc(datetime.fromisoformat(text.replace("Z", "+00:00")))
    except ValueError as exc:  # pragma: no cover - 取决于输入
        raise TimeExprError(f"无法解析时间: {value!r}") from exc


def iso(value: datetime) -> str:
    """UTC ISO-8601 文本（含 +00:00）。"""
    return to_utc(value).isoformat()


def is_stale(as_of: datetime, ttl_sec: int, *, now: datetime | None = None) -> bool:
    """判断数据是否超过 TTL。"""
    anchor = to_utc(now) if now is not None else now_utc()
    return (anchor - to_utc(as_of)).total_seconds() > float(ttl_sec)


def max_datetime(*values: datetime | None) -> datetime | None:
    """取最大的非空时间；全部为空返回 None。"""
    present = [to_utc(v) for v in values if v is not None]
    return max(present) if present else None


def min_datetime(*values: datetime | None) -> datetime | None:
    """取最小的非空时间；全部为空返回 None。"""
    present = [to_utc(v) for v in values if v is not None]
    return min(present) if present else None
