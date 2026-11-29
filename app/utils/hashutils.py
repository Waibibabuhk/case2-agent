"""参数规范化与 args_hash（说明书 §6.5）。

canonical = json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
args_hash  = sha256(f"{tool_name}:{canonical}")
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json(data: Any) -> str:
    """稳定序列化：键排序、紧凑分隔、保留中文。"""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def args_hash(tool_name: str, args: dict[str, Any] | None) -> str:
    """tool_name + 规范化 args 的 SHA256，Recommendation/ApprovalRequest/execute_tool 三处必须一致。"""
    if args is None:
        args = {}
    digest = hashlib.sha256(f"{tool_name}:{canonical_json(args)}".encode("utf-8")).hexdigest()
    return digest


def prompt_hash(text: str) -> str:
    """LLM 审计用 prompt hash（canonical JSON 文本的 SHA256）。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
