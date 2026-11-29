"""审批请求存储与执行状态机（说明书 §10.1 / §10.2 / §12.2 / §12.4）。

持久化到 `app.db` 已建好的 `approval_request` 表；所有执行状态写入都是
**带条件的单条 UPDATE**（`rowcount == 0` 即判定并发/状态冲突），因此多请求、
多进程同时审批/执行时不会出现重复执行。

状态机：

- `status`: pending → approved / rejected / cancelled / escalated
- `execution_state`: idle → in_progress → used / failed → （retry）→ idle
- 仅 `status == "approved"` 且 `execution_state == "idle"` 且未过期时，
  `issue_token()` 才能签发 token、`verify_and_check()` 才能通过。
- token 不落明文：由 request_id/tool_name/args_hash/expires_at 通过
  `app.approval.token.sign_token()` 重新派生再与传入值比较。

契约缺口说明：`approval_request` 表没有 `audit_id` 列，`mark_in_progress` /
`mark_used` / `mark_failed` 的 `audit_id` 参数为网关层审计关联保留，当前仅接收
不入库（不擅自改 `app/db.py` 的权威表结构）。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Approval state machine with atomic idle/in_progress/used/failed
# - transitions; a second concurrent execution is rejected.
# --------------------------------------------------------------------------- #

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from typing import Any

from app.approval.token import normalize_expires_at, sign_token, verify_token
from app.config import CONFIG
from app.db import connect
from app.errors import ConflictError, InvalidToken, NotFound
from app.models.domain import ApprovalRequest
from app.utils.hashutils import args_hash, canonical_json
from app.utils.timeutils import now_utc, to_utc

# 表中全部业务列（顺序固定，INSERT 复用）
_INSERT_SQL = """
INSERT INTO approval_request (
    request_id, trace_id, tool_name, args_json, args_hash, evidence_json,
    recommendation_json, llm_reasoning, status, execution_state, retry_count,
    idempotency_key, approver, reason, created_at, expires_at
) VALUES (
    :request_id, :trace_id, :tool_name, :args_json, :args_hash, :evidence_json,
    :recommendation_json, :llm_reasoning, :status, :execution_state, :retry_count,
    :idempotency_key, :approver, :reason, :created_at, :expires_at
)
"""


def _iso(value: datetime) -> str:
    """datetime → UTC ISO-8601 文本（统一 `+00:00`）。"""
    return to_utc(value).isoformat()


def _expires_text(request: ApprovalRequest) -> str:
    """取审批请求过期时间的规范化文本（参与 token 签名）。"""
    return normalize_expires_at(_iso(request.expires_at))


def _serialize(request: ApprovalRequest) -> dict[str, Any]:
    """ApprovalRequest → SQLite 行（datetime 存 ISO 文本）。"""
    return {
        "request_id": request.request_id,
        "trace_id": request.trace_id,
        "tool_name": request.tool_name,
        "args_json": canonical_json(request.args),
        "args_hash": request.args_hash,
        "evidence_json": canonical_json(request.evidence),
        "recommendation_json": canonical_json(request.recommendation.model_dump(mode="json")),
        "llm_reasoning": request.llm_reasoning,
        "status": request.status,
        "execution_state": request.execution_state,
        "retry_count": int(request.retry_count),
        "idempotency_key": request.idempotency_key,
        "approver": request.approver,
        "reason": request.reason,
        "created_at": _iso(request.created_at),
        "expires_at": _iso(request.expires_at),
    }


def _row_to_request(row: sqlite3.Row) -> ApprovalRequest:
    """SQLite 行 → ApprovalRequest（JSON 列反序列化，时间由 Pydantic 解析）。"""
    data = dict(row)
    return ApprovalRequest.model_validate(
        {
            "request_id": data["request_id"],
            "trace_id": data["trace_id"],
            "tool_name": data["tool_name"],
            "args": json.loads(data["args_json"]) if data["args_json"] else {},
            "args_hash": data["args_hash"],
            "evidence": json.loads(data["evidence_json"]) if data["evidence_json"] else [],
            "recommendation": json.loads(data["recommendation_json"]),
            "llm_reasoning": data["llm_reasoning"],
            "status": data["status"],
            "execution_state": data["execution_state"],
            "retry_count": int(data["retry_count"] or 0),
            "idempotency_key": data["idempotency_key"],
            "approver": data["approver"],
            "reason": data["reason"],
            "created_at": data["created_at"],
            "expires_at": data["expires_at"],
        }
    )


class ApprovalStore:
    """ApprovalRequest 的 SQLite 存储与状态机。"""

    def __init__(self, secret_key: str | None = None) -> None:
        self.secret_key = str(CONFIG["SECRET_KEY"]) if secret_key is None else str(secret_key)

    # ------------------------------------------------------------------ #
    # 查询 / 创建
    # ------------------------------------------------------------------ #

    def create(self, request: ApprovalRequest) -> ApprovalRequest:
        """新建审批请求（幂等边界：request_id 唯一，重复创建抛 ConflictError）。"""
        expected_hash = args_hash(request.tool_name, request.args)
        if request.args_hash != expected_hash:
            raise ConflictError(
                f"ApprovalRequest.args_hash 与 args 不一致: {request.request_id}"
                f"（期望 {expected_hash}，实际 {request.args_hash}）"
            )
        record = _serialize(request)
        with connect() as conn:
            try:
                conn.execute(_INSERT_SQL, record)
            except sqlite3.IntegrityError as exc:
                raise ConflictError(f"审批请求已存在: {request.request_id}") from exc
            row = conn.execute(
                "SELECT * FROM approval_request WHERE request_id=?", (request.request_id,)
            ).fetchone()
        if row is None:  # pragma: no cover - INSERT 后必然存在
            raise NotFound(f"审批请求不存在: {request.request_id}")
        return _row_to_request(row)

    def get(self, request_id: str) -> ApprovalRequest | None:
        """按 request_id 查询；不存在返回 None。"""
        with connect() as conn:
            row = conn.execute(
                "SELECT * FROM approval_request WHERE request_id=?", (request_id,)
            ).fetchone()
        return _row_to_request(row) if row is not None else None

    def list_pending(self) -> list[ApprovalRequest]:
        """待审批列表（按创建时间升序，先到先审）。"""
        with connect() as conn:
            rows = conn.execute(
                "SELECT * FROM approval_request WHERE status='pending' ORDER BY created_at ASC"
            ).fetchall()
        return [_row_to_request(row) for row in rows]

    # ------------------------------------------------------------------ #
    # 审批状态流转
    # ------------------------------------------------------------------ #

    def approve(self, request_id: str, approver: str | None = None) -> ApprovalRequest:
        """审批通过：仅 pending → approved，重置 token 过期时间并写幂等键。

        token 到期时间取 `now + CONFIG["approval_token_ttl_sec"]`，token 本身不落库，
        由 :meth:`issue_token` 按最新过期时间派生。
        """
        expires_at = _iso(now_utc() + timedelta(seconds=int(CONFIG["approval_token_ttl_sec"])))
        with connect() as conn:
            current = self._fetch(conn, request_id)
            cursor = conn.execute(
                "UPDATE approval_request"
                " SET status='approved', approver=:approver, expires_at=:expires_at,"
                "     idempotency_key = trace_id || ':' || request_id"
                " WHERE request_id=:request_id AND status='pending'",
                {"approver": approver, "expires_at": expires_at, "request_id": request_id},
            )
            if cursor.rowcount == 0:
                raise ConflictError(
                    f"仅 pending 审批可通过（当前 status={current.status}, request_id={request_id}）"
                )
            return self._fetch(conn, request_id)

    def reject(self, request_id: str, reason: str | None = None) -> ApprovalRequest:
        """拒绝审批：仅 pending → rejected。"""
        with connect() as conn:
            current = self._fetch(conn, request_id)
            cursor = conn.execute(
                "UPDATE approval_request SET status='rejected', reason=:reason"
                " WHERE request_id=:request_id AND status='pending'",
                {"reason": reason, "request_id": request_id},
            )
            if cursor.rowcount == 0:
                raise ConflictError(
                    f"仅 pending 审批可拒绝（当前 status={current.status}, request_id={request_id}）"
                )
            return self._fetch(conn, request_id)

    def cancel(self, request_id: str) -> ApprovalRequest:
        """取消审批：仅 pending → cancelled；approved 明确禁止取消（§12.4）。"""
        with connect() as conn:
            current = self._fetch(conn, request_id)
            if current.status == "approved":
                raise ConflictError(f"approved 审批不可取消: {request_id}")
            cursor = conn.execute(
                "UPDATE approval_request SET status='cancelled'"
                " WHERE request_id=:request_id AND status='pending'",
                {"request_id": request_id},
            )
            if cursor.rowcount == 0:
                raise ConflictError(
                    f"仅 pending 审批可取消（当前 status={current.status}, request_id={request_id}）"
                )
            return self._fetch(conn, request_id)

    def escalate(self, request_id: str, reason: str | None = None) -> ApprovalRequest:
        """转人工：pending / approved → escalated（failed 且 status=approved 同样适用）。"""
        with connect() as conn:
            current = self._fetch(conn, request_id)
            cursor = conn.execute(
                "UPDATE approval_request SET status='escalated', reason=:reason"
                " WHERE request_id=:request_id AND status IN ('pending','approved')",
                {"reason": reason, "request_id": request_id},
            )
            if cursor.rowcount == 0:
                raise ConflictError(
                    f"当前状态不可转人工（当前 status={current.status}, request_id={request_id}）"
                )
            return self._fetch(conn, request_id)

    def retry(self, request_id: str) -> ApprovalRequest:
        """failed 且未过期时重试：retry_count+1、回到 idle、重新签发 token。

        未过期判断使用审批当前 `expires_at`；`retry_count` 达到
        `CONFIG["max_tool_retries"]` 后拒绝，避免无限重试。
        """
        now = now_utc()
        max_retries = int(CONFIG["max_tool_retries"])
        new_expires_at = _iso(now + timedelta(seconds=int(CONFIG["approval_token_ttl_sec"])))
        now_text = _iso(now)
        with connect() as conn:
            current = self._fetch(conn, request_id)
            if to_utc(current.expires_at) <= now:
                raise InvalidToken(f"审批已过期，不可重试: {request_id}")
            if current.status != "approved" or current.execution_state != "failed":
                raise ConflictError(
                    "仅 approved 且 execution_state=failed 的审批可重试"
                    f"（当前 status={current.status}, execution_state={current.execution_state}）"
                )
            if current.retry_count >= max_retries:
                raise ConflictError(f"重试次数已达上限 {max_retries}: {request_id}")
            cursor = conn.execute(
                "UPDATE approval_request"
                " SET retry_count = retry_count + 1, execution_state='idle',"
                "     expires_at=:expires_at"
                " WHERE request_id=:request_id AND status='approved'"
                "   AND execution_state='failed' AND retry_count < :max_retries"
                "   AND expires_at > :now_text",
                {
                    "expires_at": new_expires_at,
                    "request_id": request_id,
                    "max_retries": max_retries,
                    "now_text": now_text,
                },
            )
            if cursor.rowcount == 0:  # 并发下已被其他请求改状态
                raise ConflictError(f"审批重试状态冲突（并发）: {request_id}")
            return self._fetch(conn, request_id)

    # ------------------------------------------------------------------ #
    # Token
    # ------------------------------------------------------------------ #

    def issue_token(self, request_id: str) -> tuple[str, str]:
        """为 approved 且未过期的审批派生执行 token。

        返回 ``(token, expires_at_iso)``；token 由落库的
        tool_name/args_hash/request_id/expires_at 重新签名得到，可重复调用。
        """
        request = self.get(request_id)
        if request is None:
            raise NotFound(f"审批请求不存在: {request_id}")
        if request.status != "approved":
            raise ConflictError(f"仅 approved 审批可签发 token（当前 status={request.status}）")
        expires_at_iso = _expires_text(request)
        if to_utc(request.expires_at) <= now_utc():
            raise InvalidToken(f"审批 token 已过期: {request_id}")
        token = sign_token(
            self.secret_key,
            request.tool_name,
            request.args_hash,
            request.request_id,
            expires_at_iso,
        )
        return token, expires_at_iso

    def verify_and_check(
        self,
        request_id: str,
        tool_name: str,
        args_hash_value: str,
        token: str,
    ) -> bool:
        """执行前完整校验：签名 / args_hash 绑定 / 未过期 / approved / idle。

        签名或绑定不通过抛 :class:`app.errors.InvalidToken`；状态不可执行抛
        :class:`app.errors.ConflictError`（网关层映射 409）。返回 ``True`` 表示可执行，
        真正的并发互斥由 :meth:`mark_in_progress` 的原子条件更新保证。
        """
        request = self.get(request_id)
        if request is None:
            raise InvalidToken(f"审批请求不存在或已失效: {request_id}")
        if request.tool_name != tool_name or request.args_hash != args_hash_value:
            raise InvalidToken("审批 token 与工具/参数绑定不一致")
        if request.status != "approved":
            raise ConflictError(f"审批状态不可执行: {request.status}")
        if request.execution_state != "idle":
            raise ConflictError(f"审批执行状态不可执行: {request.execution_state}")
        signed = verify_token(
            self.secret_key,
            token,
            request.tool_name,
            request.args_hash,
            request.request_id,
            _expires_text(request),
        )
        if not signed:
            raise InvalidToken("审批 token 无效或已过期")
        return True

    # ------------------------------------------------------------------ #
    # 执行状态（全部条件 UPDATE，扛并发）
    # ------------------------------------------------------------------ #

    def mark_in_progress(self, request_id: str, audit_id: str) -> None:
        """原子置 in_progress：WHERE status='approved' AND execution_state='idle'。

        并发的第二个请求会因 `rowcount == 0` 抛 :class:`ConflictError`（API 409）。
        `audit_id` 为网关审计关联保留（当前表结构无该列，不入库）。
        """
        del audit_id  # 契约缺口：approval_request 无 audit_id 列
        now_text = _iso(now_utc())
        with connect() as conn:
            cursor = conn.execute(
                "UPDATE approval_request SET execution_state='in_progress'"
                " WHERE request_id=:request_id AND status='approved'"
                "   AND execution_state='idle' AND expires_at > :now_text",
                {"request_id": request_id, "now_text": now_text},
            )
            if cursor.rowcount == 0:
                raise ConflictError(f"审批执行状态冲突（并发或已过期）: {request_id}")

    def mark_used(self, request_id: str, audit_id: str) -> None:
        """执行成功：in_progress/idle → used（token 单次消费，重复调用抛 ConflictError）。"""
        del audit_id  # 契约缺口：approval_request 无 audit_id 列
        with connect() as conn:
            cursor = conn.execute(
                "UPDATE approval_request SET execution_state='used'"
                " WHERE request_id=:request_id AND status='approved'"
                "   AND execution_state IN ('in_progress','idle')",
                {"request_id": request_id},
            )
            if cursor.rowcount == 0:
                raise ConflictError(f"审批执行状态冲突（重复消费或状态非法）: {request_id}")

    def mark_failed(self, request_id: str, audit_id: str, retryable: bool = True) -> None:
        """执行失败：→ failed；`retryable=False` 同时置 status=escalated 转人工。

        retryable 的审批仍保持 approved + failed，可在 TTL 内 ``retry()``；
        未传 ``audit_id`` 场景不存在（签名要求必填），审计关联不入库。
        """
        del audit_id  # 契约缺口：approval_request 无 audit_id 列
        target_status = "approved" if retryable else "escalated"
        with connect() as conn:
            cursor = conn.execute(
                "UPDATE approval_request"
                " SET execution_state='failed', status=:status"
                " WHERE request_id=:request_id AND status='approved'"
                "   AND execution_state IN ('in_progress','idle')",
                {"request_id": request_id, "status": target_status},
            )
            if cursor.rowcount == 0:
                raise ConflictError(f"审批执行状态冲突（无法标记失败）: {request_id}")

    # ------------------------------------------------------------------ #
    # 内部辅助
    # ------------------------------------------------------------------ #

    @staticmethod
    def _fetch(conn: sqlite3.Connection, request_id: str) -> ApprovalRequest:
        """在同一连接内取最新行；不存在抛 NotFound。"""
        row = conn.execute(
            "SELECT * FROM approval_request WHERE request_id=?", (request_id,)
        ).fetchone()
        if row is None:
            raise NotFound(f"审批请求不存在: {request_id}")
        return _row_to_request(row)
