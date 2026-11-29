"""审批 token：HMAC-SHA256 签名与校验（说明书 §10.2 / §6.5）。

签名文本固定为::

    f"{tool_name}:{args_hash}:{request_id}:{expires_at_iso}"

token 为 HMAC-SHA256(secret_key, 上文) 的十六进制串；token 同时绑定
工具名、参数 hash、审批请求 id 与过期时间，任何一项被替换都会导致校验失败。
`expires_at_iso` 一律先规范化为 UTC ISO-8601（`...+00:00`）再参与签名，
保证 `Z` 结尾与 `+00:00` 结尾表示同一时刻时签名一致。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - One-time HMAC approval token bound to tool name, argument hash,
# - request id and expiry; tokens are never issued by the LLM.
# --------------------------------------------------------------------------- #

from __future__ import annotations

import hashlib
import hmac
from datetime import datetime, timezone

from app.utils.timeutils import to_utc

_UTC = timezone.utc


def normalize_expires_at(expires_at_iso: str) -> str:
    """把 expires_at 规范化为 UTC ISO-8601 字符串（含 `+00:00`）。

    naive 时间按 UTC 处理；非法文本抛 ``ValueError``。
    """
    try:
        parsed = datetime.fromisoformat(str(expires_at_iso).strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"非法的 expires_at_iso: {expires_at_iso!r}") from exc
    return to_utc(parsed).isoformat()


def _signing_text(tool_name: str, args_hash_value: str, request_id: str, expires_at_iso: str) -> str:
    """构造参与 HMAC 的固定文本（字段顺序不可变）。"""
    return f"{tool_name}:{args_hash_value}:{request_id}:{expires_at_iso}"


def sign_token(
    secret_key: str,
    tool_name: str,
    args_hash_value: str,
    request_id: str,
    expires_at_iso: str,
) -> str:
    """签发审批 token（十六进制 HMAC-SHA256）。"""
    normalized = normalize_expires_at(expires_at_iso)
    text = _signing_text(tool_name, args_hash_value, request_id, normalized)
    # English: HMAC-SHA256 over tool / args_hash / request_id / expiry.
    return hmac.new(str(secret_key).encode("utf-8"), text.encode("utf-8"), hashlib.sha256).hexdigest()


def verify_token(
    secret_key: str,
    token: str,
    tool_name: str,
    args_hash_value: str,
    request_id: str,
    expires_at_iso: str,
) -> bool:
    """校验 token：签名、绑定参数与过期时间。

    返回 ``True`` 表示 token 合法且未过期；任何不合法（含已过期）返回 ``False``，
    本函数不抛异常，便于网关层统一转成 ``InvalidToken``。
    """
    if not token or not isinstance(token, str):
        return False
    try:
        normalized = normalize_expires_at(expires_at_iso)
        expires_at = datetime.fromisoformat(normalized)
    except (TypeError, ValueError):
        return False
    if expires_at <= datetime.now(_UTC):
        return False
    expected = sign_token(secret_key, tool_name, args_hash_value, request_id, normalized)
    return hmac.compare_digest(expected, token)
