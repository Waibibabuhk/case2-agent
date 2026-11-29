"""FastAPI 入口（说明书 §4 / §12）。

启动时：初始化 data 目录与 SQLite、校验配置一致性（allowed_write_tools 与 9.4 白名单）。
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request

from app import __version__
from app.agent import runtime
from app.api import routes_agent, routes_approval, routes_audit, routes_dashboard, routes_dev, routes_llm
from app.config import CONFIG


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    runtime.bootstrap()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="案例二：供应链账实不符多系统实时对齐 AI Agentic System",
        version=__version__,
        description="ERP / WMS / MES / SRM 多系统状态对齐 Agent（LLM 想，规则验，审批做）",
        lifespan=lifespan,
    )

    app.include_router(routes_agent.router)
    app.include_router(routes_dashboard.router)
    app.include_router(routes_approval.router)
    app.include_router(routes_audit.router)
    app.include_router(routes_llm.router)
    app.include_router(routes_dev.router)

    @app.middleware("http")
    async def ensure_json_charset(request: Request, call_next):
        """给 application/json 显式加 charset=utf-8。

        Windows PowerShell 5.1 的 Invoke-RestMethod 在 Content-Type 缺少 charset 时
        会按 Latin-1 解码，导致中文乱码；加上 charset 后 CLI 演示可直接读中文。
        """
        response = await call_next(request)
        content_type = response.headers.get("content-type", "")
        if content_type.startswith("application/json") and "charset" not in content_type.lower():
            response.headers["content-type"] = "application/json; charset=utf-8"
        return response

    @app.get("/", tags=["meta"])
    async def index() -> dict:
        return {
            "name": "case2-agent",
            "version": __version__,
            "llm_provider": CONFIG["llm_provider"],
            "llm_enabled": bool(CONFIG["llm_enabled"]),
            "docs": "/docs",
            "dashboard": "/dashboard/MAT-001",
        }

    @app.get("/healthz", tags=["meta"])
    async def healthz() -> dict:
        return {"ok": True, "version": __version__}

    return app


app = create_app()
