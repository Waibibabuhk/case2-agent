"""统一 Tool Gateway 执行器（严格按说明书 §8.2 顺序）。

执行顺序（不得调整）：

1. `audit.start` **先落库**——之后任何失败都必须能在 `audit_log` 找到记录；
2. `ToolNotFound`；
3. `jsonschema` 校验 input（失败 `audit.deny(status="schema_invalid")`）；
4. 权限校验（失败 `audit.deny(status="permission_denied")`）；
5. 写工具白名单 + 审批校验（`write_tool_not_allowed` / `approval_required`）；
6. 写操作原子 `mark_in_progress`（并发第二个由审批层抛 `ConflictError` → 409）；
7. `asyncio.wait_for` 按工具 timeout（可被 `tool_timeout_override` 覆盖）执行；
8. 校验 output schema（失败按执行期失败处理）；
9. `audit.success` → 写工具 `mark_used`；
10. 异常路径：`timeout` → `audit.fail(status="timeout")`；执行期异常 → `audit.fail(status="fail")`，
    已 `mark_in_progress` 的写操作统一 `mark_failed(retryable=True)`（保留 TTL 内 retry 能力）。

与说明书伪代码的两处必要偏差（均为避免契约缺陷）：

- §8.2 伪代码在内部 `audit.deny()` 后仍进入外层 `audit.fail()`，会让同一次调用被二次记账并把
  `schema_invalid` 覆盖成 `fail`；本实现保证“一次调用只有一条终态审计”。
- §8.2 伪代码用 `ctx.approval_token` 作为 `mark_*` 句柄；实际审批层（M2b）的接口是
  `mark_in_progress(request_id, audit_id)` / `mark_used` / `mark_failed`，故这里统一传
  `ctx.approval_request_id`，token 只用于 `verify_and_check`。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Single execution path for every tool call: audit first,
# - then schema, permission, approval token, timeout and result validation.
# --------------------------------------------------------------------------- #

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import jsonschema

from app.config import CONFIG
from app.errors import (
    ApprovalRequired,
    Case2Error,
    PermissionDenied,
    SchemaInvalid,
    ToolNotFound,
    WriteToolNotAllowed,
)
from app.gateway.audit import audit
from app.gateway.registry import TOOLS
from app.models.tools import ToolSpec
from app.utils.hashutils import args_hash


@dataclass(slots=True)
class ToolContext:
    """工具调用上下文（Tool Gateway 只依赖这里列出的字段）。

    Args:
        trace_id: 本次任务 trace_id（审计与幂等键来源）。
        caller: 调用方标识（写入 audit_log.caller）。
        permissions: 已授权权限集合，如 ``{"wms:read"}``。
        approval_store: 审批存储（可选）；写工具必须通过它完成 token 校验与状态流转。
        approval_request_id: 审批请求 ID（审批层注入，LLM 不得接触）。
        approval_token: 审批 token（仅用于 ``verify_and_check``，不落库、不暴露给 LLM）。
        tool_timeout_override: 覆盖工具默认超时（测试/降级演示用）。

    审批接口约定（与 `app.approval.store.ApprovalStore` 对齐）::

        verify_and_check(request_id, tool_name, args_hash_value, token) -> bool
        mark_in_progress(request_id, audit_id) -> None
        mark_used(request_id, audit_id) -> None
        mark_failed(request_id, audit_id, retryable=True) -> None
    """

    trace_id: str
    caller: str = "agent"
    permissions: set[str] = field(default_factory=set)
    approval_store: Any | None = None
    approval_request_id: str | None = None
    approval_token: str | None = None
    tool_timeout_override: float | None = None

    def _check_approval(self, tool_name: str, args: dict[str, Any] | None) -> bool:
        """走审批存储做完整校验（签名 / args_hash 绑定 / 过期 / approved / idle）。

        审批层不合规时会抛 `InvalidToken` / `ConflictError`，这里不吞掉，
        交由 executor 记 `deny` 审计后原样上抛，供 API 层映射 400/409。
        """
        if self.approval_store is None:
            return False
        return bool(
            self.approval_store.verify_and_check(
                self.approval_request_id,
                tool_name,
                args_hash(tool_name, args),
                self.approval_token,
            )
        )

    def has_approval(self, tool_name: str, args: dict[str, Any] | None) -> bool:
        """写工具是否已获得合法审批（与 `validate_approval` 同源）。"""
        return self._check_approval(tool_name, args)

    def validate_approval(self, tool_name: str, args: dict[str, Any] | None) -> bool:
        """审批校验别名；两处必须完全一致（都走 `approval_store.verify_and_check`）。"""
        return self._check_approval(tool_name, args)


# --------------------------------------------------------------------------- #
# 内部辅助
# --------------------------------------------------------------------------- #
def _deny_status(exc: Case2Error) -> str:
    """审批层异常 → 审计拒绝状态（InvalidToken → invalid_token、Conflict → conflict）。"""
    return str(getattr(exc, "code", "") or "denied")


def _timeout_for(spec: ToolSpec, ctx: ToolContext) -> float:
    """工具超时：显式覆盖优先，否则用契约中的 timeout_sec。"""
    if ctx.tool_timeout_override is not None:
        return float(ctx.tool_timeout_override)
    return float(spec.timeout_sec)


def _idempotency_key(ctx: ToolContext, audit_id: str) -> str:
    """写工具幂等键。

    优先使用审批层写入的幂等键约定 ``f"{trace_id}:{request_id}"``
    （与 `ApprovalStore.approve()` 的 `idempotency_key` 一致），
    因此同一次审批的失败重试会命同一条结果，不产生重复副作用。
    """
    if ctx.approval_request_id:
        return f"{ctx.trace_id}:{ctx.approval_request_id}"
    return f"{ctx.trace_id}:{audit_id}"


def _mark_failed(ctx: ToolContext, audit_id: str) -> None:
    """执行失败回滚审批状态：failed 且 retryable=True（TTL 内可 retry，§10.2）。"""
    if ctx.approval_store is None or not ctx.approval_request_id:
        return
    try:
        ctx.approval_store.mark_failed(ctx.approval_request_id, audit_id, retryable=True)
    except Case2Error:
        # 审批状态冲突不应覆盖原始执行异常；审计已记录 fail/timeout
        pass


def _mark_used(ctx: ToolContext, audit_id: str) -> None:
    """执行成功消费 token：in_progress → used（并发重复消费由审批层拒绝）。"""
    if ctx.approval_store is None or not ctx.approval_request_id:
        return
    ctx.approval_store.mark_used(ctx.approval_request_id, audit_id)


async def execute_tool(name: str, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    """统一工具执行入口：所有读写都必须经过这里（§8.2 硬性要求）。

    Args:
        name: 工具名，必须存在于 `app.gateway.registry.TOOLS`。
        args: 工具入参，按 `TOOL_SPECS[name].input_schema` 校验。
        ctx: 调用上下文（trace / 权限 / 审批）。

    Returns:
        工具输出 dict（已通过 output_schema 校验）。

    Raises:
        ToolNotFound: 工具未注册。
        SchemaInvalid: input / output 不符合 JSON Schema。
        PermissionDenied: 缺少工具所需权限。
        WriteToolNotAllowed: 写工具不在 `allowed_write_tools` 白名单。
        ApprovalRequired: 写工具无审批存储或审批校验不通过。
        InvalidToken / ConflictError: 审批层抛出的 token / 状态冲突。
        asyncio.TimeoutError: 工具执行超时。
    """
    call_args: dict[str, Any] = args if isinstance(args, dict) else {}
    # English: audit first, so rejected or failed calls also leave a trace.
    audit_id = audit.start(name, call_args, ctx)

    spec: ToolSpec | None = None
    audited = False  # 是否已落终态，避免同一次调用二次记账
    in_progress = False  # 写操作是否已原子占用审批请求

    try:
        # 1) 工具存在性
        if name not in TOOLS:
            failure = ToolNotFound(name)
            audit.fail(audit_id, "tool_not_found", failure)
            audited = True
            raise failure
        spec, fn = TOOLS[name]

        # 2) 输入 schema（不合法不执行）
        try:
            # English: reject malformed arguments before any side effect.
            jsonschema.validate(instance=args, schema=spec.input_schema)
        except jsonschema.ValidationError as exc:
            failure = SchemaInvalid(name, exc.message)
            audit.deny(audit_id, "schema_invalid", failure)
            audited = True
            raise failure from exc

        # 3) 权限
        if spec.required_permission not in ctx.permissions:
            failure = PermissionDenied(name, spec.required_permission)
            audit.deny(audit_id, "permission_denied", failure)
            audited = True
            raise failure

        # 4) 写工具白名单 + 审批校验
        if not spec.read_only and CONFIG["write_tools_require_approval"]:
            if name not in CONFIG["allowed_write_tools"]:
                failure = WriteToolNotAllowed(name)
                audit.deny(audit_id, "write_tool_not_allowed", failure)
                audited = True
                raise failure
            try:
                approved = ctx.has_approval(name, args if isinstance(args, dict) else None)
            except Case2Error as exc:
                # token 伪造/过期（InvalidToken）或审批状态不可执行（ConflictError）
                audit.deny(audit_id, _deny_status(exc), exc)
                audited = True
                raise
            if not approved:
                failure = ApprovalRequired(name)
                audit.deny(audit_id, "approval_required", failure)
                audited = True
                raise failure

        # 5) 写操作原子占用审批请求（并发第二请求由审批层拒绝）
        if not spec.read_only and ctx.approval_store is not None and ctx.approval_request_id:
            try:
                ctx.approval_store.mark_in_progress(ctx.approval_request_id, audit_id)
            except Case2Error as exc:
                audit.deny(audit_id, _deny_status(exc), exc)
                audited = True
                raise
            in_progress = True

        # 6) 执行（带超时）
        idempotency_key = _idempotency_key(ctx, audit_id)
        result = await asyncio.wait_for(
            fn(args, ctx, idempotency_key=idempotency_key),
            timeout=_timeout_for(spec, ctx),
        )

        # 7) 输出 schema
        try:
            jsonschema.validate(instance=result, schema=spec.output_schema)
        except jsonschema.ValidationError as exc:
            raise SchemaInvalid(name, f"输出 schema 校验失败: {exc.message}") from exc

        # 8) 成功：先审计 success，再消费 token
        audit.success(audit_id, result)
        audited = True
        if in_progress:
            _mark_used(ctx, audit_id)
        return result

    except asyncio.TimeoutError as exc:
        if not audited:
            audit.fail(audit_id, "timeout", exc)
        if in_progress:
            _mark_failed(ctx, audit_id)
        raise
    except Case2Error as exc:
        if not audited:
            audit.fail(audit_id, "fail", exc)
            if in_progress:
                _mark_failed(ctx, audit_id)
        raise
    except Exception as exc:
        if not audited:
            audit.fail(audit_id, "fail", exc)
            if in_progress:
                _mark_failed(ctx, audit_id)
        raise
