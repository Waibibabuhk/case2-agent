"""审计层：audit_log + llm_call_log（SQLite 与 JSONL 双写，说明书 §8.3）。

硬性要求：
- 工具调用先 `start()` 落库，再执行；拒绝/越权/schema 非法/超时都要 `deny()/fail()`；
- LLM 调用记录 provider/model/prompt_hash/status，默认脱敏；
- `GET /audit/{trace_id}` 合并返回 audit_log 与 llm_call_log。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - SQLite + JSONL audit logging for tool calls and LLM calls;
# - LLM payloads are redacted before being persisted.
# --------------------------------------------------------------------------- #

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import CONFIG
from app.db import connect
from app.utils.hashutils import args_hash, canonical_json, prompt_hash

_UTC = timezone.utc
_SENSITIVE_KEYS = {
    "approval_token",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "secret",
    "password",
    "llm_api_key",
    "access_token",
    "cookie",
}


def _now_iso() -> str:
    return datetime.now(_UTC).isoformat()


def _ctx_get(ctx: Any, key: str, default: Any = None) -> Any:
    if ctx is None:
        return default
    if isinstance(ctx, dict):
        return ctx.get(key, default)
    return getattr(ctx, key, default)


def redact(value: Any, keys: set[str] | None = None) -> Any:
    """递归脱敏（LLM 审计默认开启）。"""
    target_keys = keys or _SENSITIVE_KEYS
    if isinstance(value, dict):
        return {
            k: ("***REDACTED***" if str(k).lower() in target_keys else redact(v, target_keys))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact(item, target_keys) for item in value]
    return value


def _append_jsonl(filename: str, payload: dict[str, Any]) -> None:
    try:
        directory = Path(CONFIG["jsonl_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / filename).open("a", encoding="utf-8") as fh:
            fh.write(canonical_json(payload) + "\n")
    except OSError:  # pragma: no cover - 磁盘异常不应阻塞主流程
        pass


class AuditLog:
    """工具调用审计。"""

    def __init__(self) -> None:
        self._started_at: dict[str, float] = {}

    def start(self, tool: str, args: dict[str, Any], ctx: Any, caller: str | None = None) -> str:
        audit_id = str(uuid.uuid4())
        trace_id = str(_ctx_get(ctx, "trace_id", "unknown"))
        resolved_caller = caller or str(_ctx_get(ctx, "caller", "agent"))
        record = {
            "id": audit_id,
            "trace_id": trace_id,
            "tool": tool,
            "args_hash": args_hash(tool, args),
            "caller": resolved_caller,
            "result_status": "started",
            "latency_ms": None,
            "timestamp": _now_iso(),
            "error": None,
            "result_json": None,
        }
        with connect() as conn:
            conn.execute(
                "INSERT INTO audit_log (id, trace_id, tool, args_hash, caller, result_status, latency_ms, timestamp, error, result_json)"
                " VALUES (:id, :trace_id, :tool, :args_hash, :caller, :result_status, :latency_ms, :timestamp, :error, :result_json)",
                record,
            )
        _append_jsonl("audit.jsonl", record)
        self._started_at[audit_id] = time.perf_counter()
        return audit_id

    def _latency(self, audit_id: str) -> int:
        started = self._started_at.pop(audit_id, None)
        if started is None:
            return 0
        return int((time.perf_counter() - started) * 1000)

    def _finish(
        self,
        audit_id: str,
        status: str,
        *,
        error: str | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        latency = self._latency(audit_id)
        result_json = canonical_json(result) if result is not None else None
        with connect() as conn:
            conn.execute(
                "UPDATE audit_log SET result_status=?, latency_ms=?, error=?, result_json=? WHERE id=?",
                (status, latency, error, result_json, audit_id),
            )
            row = conn.execute("SELECT * FROM audit_log WHERE id=?", (audit_id,)).fetchone()
        if row is not None:
            _append_jsonl("audit.jsonl", dict(row))

    def success(self, audit_id: str, result: dict[str, Any]) -> None:
        self._finish(audit_id, "success", result=result)

    def deny(self, audit_id: str, status: str, error: BaseException | str) -> None:
        self._finish(audit_id, status, error=str(error))

    def fail(self, audit_id: str, status: str, error: BaseException | str) -> None:
        self._finish(audit_id, status, error=str(error))


class LlmAuditLog:
    """LLM 调用审计。"""

    def record(
        self,
        trace_id: str,
        node: str,
        provider: str,
        model: str,
        payload: Any,
        output: Any,
        status: str,
        latency_ms: int,
        error: str | None = None,
        prompt_text: str | None = None,
    ) -> str:
        if not CONFIG["llm_audit_enabled"]:
            return ""
        record_id = str(uuid.uuid4())
        text = prompt_text if prompt_text is not None else canonical_json(payload)
        if CONFIG["llm_audit_redact"]:
            payload = redact(payload)
            output = redact(output) if output is not None else None
        record = {
            "id": record_id,
            "trace_id": trace_id,
            "node": node,
            "provider": provider,
            "model": model,
            "prompt_hash": prompt_hash(text),
            "input_json": canonical_json(payload) if payload is not None else None,
            "output_json": canonical_json(output) if output is not None else None,
            "status": status,
            "latency_ms": latency_ms,
            "error": error,
            "timestamp": _now_iso(),
        }
        with connect() as conn:
            conn.execute(
                "INSERT INTO llm_call_log (id, trace_id, node, provider, model, prompt_hash, input_json, output_json, status, latency_ms, error, timestamp)"
                " VALUES (:id, :trace_id, :node, :provider, :model, :prompt_hash, :input_json, :output_json, :status, :latency_ms, :error, :timestamp)",
                record,
            )
        _append_jsonl("llm.jsonl", record)
        return record_id

    def success(
        self,
        trace_id: str,
        node: str,
        provider: str,
        model: str,
        payload: Any,
        output: Any,
        latency_ms: int,
        prompt_text: str | None = None,
    ) -> str:
        return self.record(trace_id, node, provider, model, payload, output, "success", latency_ms, prompt_text=prompt_text)

    def fail(
        self,
        trace_id: str,
        node: str,
        provider: str,
        model: str,
        payload: Any,
        error: BaseException | str,
        latency_ms: int,
        status: str = "invalid",
        prompt_text: str | None = None,
    ) -> str:
        return self.record(
            trace_id, node, provider, model, payload, None, status, latency_ms, error=str(error), prompt_text=prompt_text
        )


def read_trace(trace_id: str) -> dict[str, Any]:
    """合并 audit_log 与 llm_call_log（GET /audit/{trace_id} 数据源）。"""
    with connect() as conn:
        audit_rows = [dict(r) for r in conn.execute(
            "SELECT * FROM audit_log WHERE trace_id=? ORDER BY timestamp ASC", (trace_id,)
        ).fetchall()]
        llm_rows = [dict(r) for r in conn.execute(
            "SELECT * FROM llm_call_log WHERE trace_id=? ORDER BY timestamp ASC", (trace_id,)
        ).fetchall()]
    for row in audit_rows:
        if row.get("result_json"):
            try:
                row["result_json"] = json.loads(row["result_json"])
            except (TypeError, ValueError):
                pass
    for row in llm_rows:
        for key in ("input_json", "output_json"):
            if row.get(key):
                try:
                    row[key] = json.loads(row[key])
                except (TypeError, ValueError):
                    pass
    return {"trace_id": trace_id, "audit_log": audit_rows, "llm_call_log": llm_rows}


audit = AuditLog()
audit_llm = LlmAuditLog()
