"""异常定义（Tool Gateway / 审批层共用）。

审计要求：这些异常在抛出前必须已经落库（说明书 §8.2 硬性要求）。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Domain errors mapped to HTTP 400/404/409 by the API layer.
# --------------------------------------------------------------------------- #

from __future__ import annotations


class Case2Error(RuntimeError):
    """项目内所有业务异常的基类。"""

    code = "case2_error"


class ToolNotFound(Case2Error):
    code = "tool_not_found"

    def __init__(self, tool_name: str):
        super().__init__(f"工具不存在: {tool_name}")
        self.tool_name = tool_name


class SchemaInvalid(Case2Error):
    code = "schema_invalid"

    def __init__(self, tool_name: str, detail: str):
        super().__init__(f"schema 校验失败 ({tool_name}): {detail}")
        self.tool_name = tool_name
        self.detail = detail


class PermissionDenied(Case2Error):
    code = "permission_denied"

    def __init__(self, tool_name: str, permission: str | None = None):
        super().__init__(f"权限不足: {tool_name} 需要 {permission}")
        self.tool_name = tool_name
        self.permission = permission


class WriteToolNotAllowed(Case2Error):
    code = "write_tool_not_allowed"

    def __init__(self, tool_name: str):
        super().__init__(f"写工具不在 allowed_write_tools 白名单: {tool_name}")
        self.tool_name = tool_name


class ApprovalRequired(Case2Error):
    code = "approval_required"

    def __init__(self, tool_name: str):
        super().__init__(f"写操作必须经过审批: {tool_name}")
        self.tool_name = tool_name


class InvalidToken(Case2Error):
    code = "invalid_token"


class ConflictError(Case2Error):
    """并发/状态冲突（API 层映射为 409）。"""

    code = "conflict"


class NotFound(Case2Error):
    """资源不存在（API 层映射为 404）。"""

    code = "not_found"
