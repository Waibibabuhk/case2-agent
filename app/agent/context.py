"""Agent 运行时上下文（在节点之间共享，不进入 LangGraph state）。

说明：说明书 §5 目录没有 context.py，把它单独拆出以避免 `runtime <-> nodes` 循环导入；
README 的目录说明里会注明。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.agent.llm_client import LLMClient
from app.approval.router import ApprovalRouter
from app.approval.store import ApprovalStore
from app.config import CONFIG
from app.memory.case_store import CaseStore
from app.models.master_data import MockMasterData

# Agent 持有的工具权限：读全部 + 写全部（写仍被 token/审批闸门拦住）
AGENT_PERMISSIONS: set[str] = {
    "erp:read",
    "wms:read",
    "mes:read",
    "srm:read",
    "erp:write",
    "wms:write",
    "mes:write",
    "srm:write",
}


@dataclass
class AgentContext:
    """一次 Agent 运行所需的依赖集合。"""

    trace_id: str
    master: MockMasterData
    llm: LLMClient
    approval_store: ApprovalStore
    router: ApprovalRouter
    case_store: CaseStore | None = None
    permissions: set[str] = field(default_factory=lambda: set(AGENT_PERMISSIONS))
    config: dict[str, Any] = field(default_factory=lambda: dict(CONFIG))
    caller: str = "agent"

    @property
    def llm_enabled(self) -> bool:
        return bool(self.config.get("llm_enabled", True))

    def tool_context(
        self,
        *,
        approval_request_id: str | None = None,
        approval_token: str | None = None,
        caller: str | None = None,
    ):
        """构造 Tool Gateway 的 ToolContext（延迟 import，避免循环依赖）。"""
        from app.gateway.executor import ToolContext

        return ToolContext(
            trace_id=self.trace_id,
            caller=caller or self.caller,
            permissions=set(self.permissions),
            approval_store=self.approval_store,
            approval_request_id=approval_request_id,
            approval_token=approval_token,
        )
