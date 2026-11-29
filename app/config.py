"""全局配置与启动一致性校验。

设计要点（对应说明书 §11）：
- `write_tools_require_approval` 是代码级硬开关，不依赖 prompt；
- LLM 不可用不阻塞主流程（`llm_fallback_to_rules`）；
- 启动时校验 `allowed_write_tools` 与 9.4 action_type 白名单中 `read_only=False` 的集合一致，
  不一致直接启动失败，避免“多源真相漂移”。
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Central configuration and startup consistency checks.
# - The allowed write-tool list is validated against the action whitelist.
# --------------------------------------------------------------------------- #

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
MOCK_DIR = BASE_DIR / "mock_data"
DATA_DIR = Path(os.environ.get("CASE2_DATA_DIR", str(BASE_DIR / "data")))
DB_PATH = Path(os.environ.get("CASE2_DB_PATH", str(DATA_DIR / "case2.db")))
JSONL_DIR = DATA_DIR / "jsonl"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


CONFIG: dict[str, Any] = {
    # ---- 安全 / 数据新鲜度 ----
    "SECRET_KEY": os.environ.get("CASE2_SECRET_KEY", "demo-secret-change-in-prod"),
    "data_ttl_sec": _env_int("CASE2_DATA_TTL_SEC", 300),
    "timezone": "UTC",
    "polling_interval_sec": _env_int("CASE2_POLLING_INTERVAL_SEC", 1),
    # ---- 审批 / 写操作闸门 ----
    "confidence_auto_execute_threshold": _env_float("CASE2_AUTO_EXECUTE_THRESHOLD", 0.8),
    "confidence_escalate_threshold": _env_float("CASE2_ESCALATE_THRESHOLD", 0.5),
    "write_tools_require_approval": _env_bool("CASE2_WRITE_REQUIRE_APPROVAL", True),
    "approval_token_ttl_sec": _env_int("CASE2_APPROVAL_TOKEN_TTL_SEC", 300),
    "max_tool_retries": _env_int("CASE2_MAX_TOOL_RETRIES", 2),
    "mock_dynamic_as_of": _env_bool("CASE2_MOCK_DYNAMIC_AS_OF", True),
    "allowed_write_tools": [
        "erp.adjust_schedule",
        "wms.transfer_stock",
        "mes.expedite_order",
        "srm.send_escalation",
    ],
    # ---- LLM 认知层 ----
    "llm_enabled": _env_bool("CASE2_LLM_ENABLED", True),
    "llm_provider": os.environ.get("CASE2_LLM_PROVIDER", "mock"),
    "llm_model": os.environ.get("CASE2_LLM_MODEL", "gpt-4o-mini"),
    "llm_base_url": os.environ.get("CASE2_LLM_BASE_URL") or None,
    "llm_api_key_env": os.environ.get("CASE2_LLM_API_KEY_ENV", "LLM_API_KEY"),
    "llm_temperature": _env_float("CASE2_LLM_TEMPERATURE", 0.1),
    "llm_max_tokens": _env_int("CASE2_LLM_MAX_TOKENS", 1200),
    "llm_timeout_sec": _env_int("CASE2_LLM_TIMEOUT_SEC", 20),
    "llm_fallback_to_rules": _env_bool("CASE2_LLM_FALLBACK_TO_RULES", True),
    "llm_max_observe_steps": _env_int("CASE2_LLM_MAX_OBSERVE_STEPS", 3),
    "llm_max_recommendation_candidates": _env_int("CASE2_LLM_MAX_REC_CANDIDATES", 5),
    "llm_confidence_max": _env_float("CASE2_LLM_CONFIDENCE_MAX", 0.95),
    "llm_audit_enabled": _env_bool("CASE2_LLM_AUDIT_ENABLED", True),
    "llm_audit_redact": _env_bool("CASE2_LLM_AUDIT_REDACT", True),
    # ---- 案例记忆 ----
    "case_memory_enabled": _env_bool("CASE2_CASE_MEMORY_ENABLED", True),
    "case_memory_top_k": _env_int("CASE2_CASE_MEMORY_TOP_K", 3),
    # ---- 路径 ----
    "mock_dir": str(MOCK_DIR),
    "db_path": str(DB_PATH),
    "jsonl_dir": str(JSONL_DIR),
}


class ConfigError(RuntimeError):
    """配置不一致导致启动失败。"""


def validate_startup_config(config: dict[str, Any] | None = None) -> None:
    """启动一致性校验（说明书 §8.1：不一致启动失败）。

    只允许一个“写工具真相”来源：§9.4 action_type 白名单中 read_only=False 的工具集合。
    """
    from app.models.tools import ACTION_TYPES, TOOL_SPECS

    cfg = CONFIG if config is None else config
    allowed = list(cfg.get("allowed_write_tools") or [])
    if len(allowed) != len(set(allowed)):
        raise ConfigError(f"allowed_write_tools 存在重复项: {allowed}")

    whitelist = sorted(
        spec.tool_name
        for spec in ACTION_TYPES.values()
        if spec.tool_name is not None and spec.read_only is False
    )
    if sorted(allowed) != whitelist:
        raise ConfigError(
            "allowed_write_tools 与 9.4 action_type 白名单不一致: "
            f"config={sorted(allowed)} whitelist={whitelist}"
        )

    write_tools = sorted(spec.name for spec in TOOL_SPECS.values() if not spec.read_only)
    if write_tools != whitelist:
        raise ConfigError(
            "写工具清单与 action_type 白名单不一致: "
            f"tools={write_tools} whitelist={whitelist}"
        )

    if not (0 < float(cfg["confidence_escalate_threshold"]) < float(cfg["confidence_auto_execute_threshold"]) <= 1.0):
        raise ConfigError("置信度阈值必须满足 0 < escalate < auto_execute <= 1")

    if float(cfg["llm_confidence_max"]) > 1.0 or float(cfg["llm_confidence_max"]) <= 0:
        raise ConfigError("llm_confidence_max 必须落在 (0, 1]")

    if int(cfg["approval_token_ttl_sec"]) <= 0:
        raise ConfigError("approval_token_ttl_sec 必须为正数")


def ensure_data_dirs() -> None:
    """确保 SQLite / JSONL 目录存在。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    Path(CONFIG["jsonl_dir"]).mkdir(parents=True, exist_ok=True)
