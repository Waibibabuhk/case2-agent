"""SQLite 存储层：所有表结构 + 连接/事务辅助。

表清单（说明书 §6.4 / §8.3 / §9.6 / §10.1 / §11）：
- audit_log        工具调用审计
- llm_call_log     LLM 调用审计
- agent_checkpoint Agent 状态检查点（审批恢复）
- approval_request 写操作审批请求
- case_memory      案例记忆（仅终态写入）
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - SQLite schema and connection helpers for audit, LLM logs,
# - checkpoints, approval requests and case memory.
# --------------------------------------------------------------------------- #

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.config import CONFIG, ensure_data_dirs

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS audit_log (
        id TEXT PRIMARY KEY,
        trace_id TEXT NOT NULL,
        tool TEXT NOT NULL,
        args_hash TEXT NOT NULL,
        caller TEXT NOT NULL,
        result_status TEXT NOT NULL,
        latency_ms INTEGER,
        timestamp TEXT NOT NULL,
        error TEXT,
        result_json TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_audit_trace ON audit_log(trace_id)",
    """
    CREATE TABLE IF NOT EXISTS llm_call_log (
        id TEXT PRIMARY KEY,
        trace_id TEXT NOT NULL,
        node TEXT NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        prompt_hash TEXT NOT NULL,
        input_json TEXT,
        output_json TEXT,
        status TEXT NOT NULL,
        latency_ms INTEGER,
        error TEXT,
        timestamp TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_llm_trace ON llm_call_log(trace_id)",
    """
    CREATE TABLE IF NOT EXISTS agent_checkpoint (
        trace_id TEXT PRIMARY KEY,
        state_json TEXT NOT NULL,
        resume_lock INTEGER NOT NULL DEFAULT 0,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS approval_request (
        request_id TEXT PRIMARY KEY,
        trace_id TEXT NOT NULL,
        tool_name TEXT NOT NULL,
        args_json TEXT NOT NULL,
        args_hash TEXT NOT NULL,
        evidence_json TEXT,
        recommendation_json TEXT,
        llm_reasoning TEXT,
        status TEXT NOT NULL,
        execution_state TEXT NOT NULL DEFAULT 'idle',
        retry_count INTEGER NOT NULL DEFAULT 0,
        idempotency_key TEXT,
        approver TEXT,
        reason TEXT,
        created_at TEXT NOT NULL,
        expires_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_approval_trace ON approval_request(trace_id)",
    "CREATE INDEX IF NOT EXISTS idx_approval_status ON approval_request(status)",
    """
    CREATE TABLE IF NOT EXISTS case_memory (
        case_id TEXT PRIMARY KEY,
        material_id TEXT NOT NULL,
        conflict_types TEXT NOT NULL,
        selected_action TEXT,
        outcome TEXT NOT NULL,
        summary TEXT NOT NULL,
        embedding_json TEXT,
        created_at TEXT NOT NULL
    )
    """,
)


def db_path() -> Path:
    return Path(CONFIG["db_path"])


def init_db(path: str | Path | None = None) -> Path:
    """创建目录并初始化所有表；返回实际使用的 db 路径。"""
    ensure_data_dirs()
    target = Path(path) if path is not None else db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        for stmt in _SCHEMA_STATEMENTS:
            conn.execute(stmt)
        conn.commit()
    finally:
        conn.close()
    return target


@contextmanager
def connect(path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """短连接上下文：进入时建表，退出时提交并关闭。"""
    target = init_db(path)
    conn = sqlite3.connect(target, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def reset_db(path: str | Path | None = None) -> None:
    """测试用：删除并重建数据库。"""
    target = Path(path) if path is not None else db_path()
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(target) + suffix)
        if candidate.exists():
            candidate.unlink()
    init_db(target)
