"""时间工具单测：相对时间解析、TTL 判断、payload 不含 as_of。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.models.domain import MaterialState, SourceStatus
from app.utils.timeutils import (
    TimeExprError,
    is_stale,
    max_datetime,
    min_datetime,
    parse_time_value,
    resolve_time_expr,
    to_utc,
)

BASE = datetime(2026, 11, 20, 9, 0, 0, tzinfo=timezone.utc)


def test_resolve_now():
    assert resolve_time_expr("now", base=BASE) == BASE
    assert resolve_time_expr("NOW", base=BASE) == BASE


@pytest.mark.parametrize(
    ("expr", "delta"),
    [
        ("now+2d", timedelta(days=2)),
        ("now-1d", timedelta(days=-1)),
        ("now+3h", timedelta(hours=3)),
        ("now-30m", timedelta(minutes=-30)),
        ("now+0d", timedelta(0)),
    ],
)
def test_resolve_offsets(expr, delta):
    assert resolve_time_expr(expr, base=BASE) == BASE + delta


@pytest.mark.parametrize("expr", ["", "now+", "now 2d", "tomorrow", "now+2s", "now*2d"])
def test_resolve_invalid(expr):
    with pytest.raises(TimeExprError):
        resolve_time_expr(expr, base=BASE)


def test_parse_iso_and_relative():
    parsed = parse_time_value("2026-11-20T09:00:00+00:00")
    assert parsed == BASE
    assert parsed.tzinfo is not None
    zulu = parse_time_value("2026-11-20T17:00:00Z")
    assert zulu == BASE + timedelta(hours=8)
    assert parse_time_value("now+1d", base=BASE) == BASE + timedelta(days=1)


def test_to_utc_naive_is_utc():
    naive = datetime(2026, 11, 20, 9, 0, 0)
    assert to_utc(naive) == BASE
    assert to_utc(naive).tzinfo == timezone.utc


def test_is_stale():
    assert is_stale(BASE - timedelta(seconds=301), 300, now=BASE) is True
    assert is_stale(BASE - timedelta(seconds=300), 300, now=BASE) is False
    assert is_stale(BASE, 300, now=BASE) is False


def test_max_min_datetime():
    later = BASE + timedelta(days=1)
    assert max_datetime(BASE, None, later) == later
    assert min_datetime(BASE, None, later) == BASE
    assert max_datetime(None, None) is None


def test_payload_must_not_contain_as_of():
    with pytest.raises(ValueError):
        MaterialState(
            material_id="MAT-001",
            system="ERP",
            as_of=BASE,
            source_status=SourceStatus.FRESH,
            payload={"as_of": "now"},
        )
    state = MaterialState(
        material_id="MAT-001",
        system="ERP",
        as_of=BASE,
        source_status=SourceStatus.FRESH,
        payload={"kit_ready": True},
        raw={"material_id": "MAT-001", "kit_ready": True, "as_of": "now"},
    )
    assert state.payload == {"kit_ready": True}
    assert state.raw["as_of"] == "now"
