r"""Streamlit 三屏中文界面（说明书 §10.3）。

设计目标：
1. 快速上手：侧边栏「三步上手」+ 页内「一键演示」+ 每个区块都有一句话说明；
2. 每个部分都可理解：状态、严重度、置信度、主建议/辅助核查、审批、审计全部中文化并配名词解释；
3. 页面主体尽量不出现英文：系统名保留 ERP/WMS/MES/SRM 缩写（业务通用），其余字段、状态、
   动作名、表头全部中文；原始技术字段折叠在「技术细节」里。

启动（先起后端）：
    .\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
    .\.venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py

环境变量：CASE2_API_URL，默认 http://127.0.0.1:8000
"""

# --------------------------------------------------------------------------- #
# English notes (non-executable):
# - Three-screen Streamlit UI: dashboard, recommendations/approval,
# - and decision log with read-only Q&A.
# --------------------------------------------------------------------------- #

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import streamlit as st

API_BASE = os.environ.get("CASE2_API_URL", "http://127.0.0.1:8000")
LOCAL_TZ = ZoneInfo("Asia/Shanghai")
MATERIAL_DEFAULT = "MAT-001"

st.set_page_config(page_title="供应链账实对齐助手", page_icon="🧭", layout="wide")

# --------------------------------------------------------------------------- #
# 中文术语字典
# --------------------------------------------------------------------------- #

SYSTEM_INFO: dict[str, dict[str, str]] = {
    "ERP": {
        "name": "ERP 计划系统",
        "short": "ERP",
        "meaning": "面向未来：按账面、在途、在制算出“计划上够不够”",
    },
    "WMS": {
        "name": "WMS 仓储系统",
        "short": "WMS",
        "meaning": "面向此刻：仓库里实际能拣出多少实物",
    },
    "MES": {
        "name": "MES 制造执行",
        "short": "MES",
        "meaning": "在制工单做到哪一步、什么时候能完工",
    },
    "SRM": {
        "name": "SRM 供应商协同",
        "short": "SRM",
        "meaning": "供应商承诺的交期是否已经延迟",
    },
}

FRESHNESS_LABELS = {
    "fresh": ("🟢 新鲜", "green"),
    "stale": ("🟠 已过期", "orange"),
    "missing": ("🔴 缺失", "red"),
}

SEVERITY_LABELS = {
    "high": ("🔴 高", "red"),
    "medium": ("🟠 中", "orange"),
    "low": ("🟡 低", "yellow"),
}

RISK_LABELS = {
    "high": ("🔴 高", "red"),
    "medium": ("🟠 中", "orange"),
    "low": ("🟢 低", "green"),
}

CONFLICT_LABELS = {
    "planned_vs_physical": "计划齐套 vs 实物无货",
    "wip_not_ready": "在制未完工",
    "supplier_delay_unreflected": "供应商延迟未同步",
    "sync_lag": "系统同步延迟",
    "reservation_mismatch": "预留口径不一致",
    "quality_or_batch_blocked": "质检冻结/批次不合格",
}

ACTION_LABELS = {
    "cross_warehouse_transfer": "跨仓调拨（补实物缺口）",
    "escalate_supplier": "供应商催交（提前到货）",
    "expedite_wip": "在制催办（提前完工）",
    "delay_schedule": "排产延后（兜底方案）",
    "check_wms_receiving": "核查收货待上架",
    "check_wms_quality": "核查质检冻结批次",
    "manual_review": "转人工复核",
}

STATUS_LABELS = {
    "running": ("⏳ 推理中", "gray"),
    "waiting_selection": ("👆 待选择建议", "blue"),
    "waiting_approval": ("🛂 待审批", "blue"),
    "executing": ("⚙️ 执行中", "blue"),
    "completed": ("✅ 已完成", "green"),
    "rejected": ("🙅 已拒绝", "red"),
    "escalated": ("🙋 已转人工", "orange"),
    "failed": ("❌ 执行失败", "red"),
}

APPROVAL_STATUS_LABELS = {
    "pending": "待审批",
    "approved": "已批准",
    "rejected": "已拒绝",
    "cancelled": "已取消",
    "escalated": "已转人工",
    "not_required": "无需审批",
}

SOURCE_LABELS = {"llm": "大模型建议", "rule": "规则建议"}

PROVIDER_LABELS = {
    "mock": "模拟模型（离线演示）",
    "openai_compatible": "在线/本地兼容模型",
    "qwen": "通义千问",
    "local": "本地模型（如 Ollama）",
    "lmstudio": "LM Studio 本地模型",
    "disabled": "未启用",
}

MODE_LABELS = {
    "llm": "大模型模式（规则校验把关）",
    "rule_fallback": "规则兜底模式（大模型不可用）",
}

NODE_LABELS = {
    "observe": ("① 观察四系统", "读取四个系统当前状态，并检查数据是否新鲜"),
    "detect_conflict": ("② 检测矛盾", "由规则判定主矛盾；大模型只补充根因猜测，不改变结论"),
    "cross_validate": ("③ 交叉验证", "复核数据质量，必要时提升严重度或转人工"),
    "recommend": ("④ 生成建议", "生成需要审批的处置建议，以及只读的辅助核查建议"),
    "route_approval": ("⑤ 审批路由", "按规则决定：直接执行 / 创建审批 / 转人工"),
    "execute_write": ("⑥ 执行动作", "只执行已获批的动作，token 与参数指纹双重校验"),
    "verify": ("⑦ 执行后对账", "对比执行前后各系统数值，标注是否真正回写"),
    "reflect": ("⑧ 复盘与记忆", "总结本次处理，并写入案例记忆供下次参考"),
}

TOOL_LABELS = {
    "erp.get_kit_status": "ERP 齐套查询",
    "wms.get_physical_stock": "WMS 实物库存查询",
    "mes.get_wip_status": "MES 在制状态查询",
    "srm.get_lead_time": "SRM 交期查询",
    "wms.get_receiving_status": "WMS 收货待上架核查",
    "wms.get_quality_status": "WMS 质检状态核查",
    "mes.expedite_order": "MES 工单催办",
    "srm.send_escalation": "SRM 供应商催办",
    "wms.transfer_stock": "WMS 跨仓调拨",
    "erp.adjust_schedule": "ERP 排产调整",
}

PAYLOAD_LABELS: dict[str, dict[str, str]] = {
    "ERP": {
        "kit_ready": "是否齐套",
        "available_qty": "账面可用",
        "planned_available": "计划可用",
        "in_transit": "在途量",
        "in_production": "在制量",
        "reserved": "已预留",
    },
    "WMS": {
        "physical_available": "实物可拣",
        "receiving_pending": "收货待上架",
        "quality_frozen": "质检冻结",
        "expired_qty": "过期数量",
        "reserved": "已锁定",
        "other_warehouse_qty": "其他仓可调拨",
    },
    "MES": {
        "wip_status": "在制状态",
        "wip_qty": "在制数量",
        "work_order_id": "工单号",
        "expected_completion": "预计完工",
    },
    "SRM": {
        "lead_time_delayed": "交期是否延迟",
        "original_date": "原承诺交期",
        "promised_date": "当前承诺交期",
        "supplier_confirm_status": "供应商确认",
        "po_id": "采购单号",
    },
}

MES_STATUS_LABELS = {
    "not_started": "未开始",
    "in_progress": "进行中",
    "completed": "已完工",
}

SUPPLIER_CONFIRM_LABELS = {
    "confirmed": "已确认",
    "pending": "待确认",
    "unreachable": "联系不上",
}

TOOL_RESULT_LABELS = {
    "success": "成功",
    "fail": "失败",
    "denied": "被拒绝",
    "approval_required": "缺少审批",
    "timeout": "超时",
    "schema_invalid": "参数不合法",
    "permission_denied": "权限不足",
    "write_tool_not_allowed": "写工具未授权",
    "tool_not_found": "工具不存在",
    "invalid_token": "审批凭证无效",
    "conflict": "状态冲突",
    "started": "已开始",
}

LLM_STATUS_LABELS = {
    "success": "成功",
    "invalid": "输出不合法",
    "timeout": "超时",
    "fallback": "规则兜底",
}


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #


def api(method: str, path: str, **kwargs: Any) -> tuple[dict[str, Any] | None, str | None]:
    """调用后端接口，返回（数据, 中文错误）。"""
    try:
        response = httpx.request(method, f"{API_BASE}{path}", timeout=60.0, **kwargs)
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail")
            except Exception:
                detail = response.text
            return None, f"后端返回错误（{response.status_code}）：{detail}"
        return response.json(), None
    except httpx.HTTPError:
        return None, "无法连接后端服务。请确认已启动后端，然后刷新页面。"


def zh(mapping: dict, key: str | None, default: str = "未知") -> str:
    value = mapping.get(key or "", default)
    if isinstance(value, tuple):
        return str(value[0])
    return str(value)


def chip(text: str, color: str = "gray") -> str:
    return f'<span class="badge badge-{color}">{text}</span>'


def pct(value: Any) -> str:
    try:
        return f"{float(value) * 100:.0f}%"
    except (TypeError, ValueError):
        return "-"


def fmt_time(value: Any) -> str:
    """ISO 时间 → 「11月26日 18:09（北京时间）」；解析失败原样返回。"""
    if not value:
        return "—"
    try:
        text = str(value).replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        local = dt.astimezone(LOCAL_TZ)
        return local.strftime("%m月%d日 %H:%M")
    except (TypeError, ValueError):
        return str(value)


def age_text(seconds: Any) -> str:
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return "—"
    if value < 60:
        return f"{value:.0f} 秒前"
    if value < 3600:
        return f"{value / 60:.0f} 分钟前"
    return f"{value / 3600:.1f} 小时前"


def poll_until_done(trace_id: str, *, timeout_sec: int = 40) -> dict[str, Any] | None:
    """等待推理/执行结束，返回最新状态。"""
    deadline = time.time() + timeout_sec
    data: dict[str, Any] | None = None
    while time.time() < deadline:
        data, error = api("GET", f"/agent/{trace_id}")
        if error:
            return None
        if data.get("status") not in {"running", "executing"}:
            return data
        time.sleep(0.8)
    return data


def find_recommendation(state: dict[str, Any], rec_id: str | None) -> dict[str, Any] | None:
    if not rec_id:
        return None
    for rec in list(state.get("recommendations") or []) + list(state.get("auxiliary_recommendations") or []):
        if rec.get("rec_id") == rec_id:
            return rec
    return None


def short_error(error: str) -> str:
    """把后端错误压缩成一句可读提示。"""
    return (error or "未知错误").strip()


def conflict_name_map(state: dict[str, Any]) -> dict[str, str]:
    """矛盾编号 → 中文名称，避免页面出现英文编号。"""
    return {
        conflict.get("conflict_id"): zh(CONFLICT_LABELS, conflict.get("conflict_type"))
        for conflict in (state.get("conflicts") or [])
    }


def evidence_text(state: dict[str, Any], refs: list[str] | None) -> str:
    mapping = conflict_name_map(state)
    names = [mapping.get(ref, "其他矛盾") for ref in (refs or [])]
    return "、".join(names) if names else "—"


# 用户可见文本的兜底中文化：即使后端/历史数据里带了英文枚举，也不直接显示英文
_LOCALIZE_PATTERNS: list[tuple[str, str]] = [
    ("planned_vs_physical", "计划齐套 vs 实物无货"),
    ("quality_or_batch_blocked", "质检冻结/批次不合格"),
    ("supplier_delay_unreflected", "供应商延迟未同步"),
    ("reservation_mismatch", "预留口径不一致"),
    ("wip_not_ready", "在制未完工"),
    ("sync_lag", "系统同步延迟"),
    ("LLM", "大模型"),
    ("Mock", "模拟"),
    ("mock", "模拟"),
    ("Agent", "助手"),
    ("STALE", "已过期"),
    ("MISSING", "缺失"),
    ("pending", "待确认"),
    ("trace", "诊断记录"),
    ("high", "高"),
    ("medium", "中"),
    ("low", "低"),
]


def localize_text(value: Any) -> str:
    """把用户可见文本里的英文枚举/术语替换成中文（兜底，正常后端已中文化）。"""
    if value is None:
        return ""
    import re as _re

    text = str(value)
    for source, target in _LOCALIZE_PATTERNS:
        text = _re.sub(rf"\b{_re.escape(source)}\b", target, text)
    return text


# --------------------------------------------------------------------------- #
# 页面样式
# --------------------------------------------------------------------------- #

st.markdown(
    """
    <style>
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 4px;
        white-space: nowrap;
    }
    .badge-green  { background: #e6f4ea; color: #1e7e34; }
    .badge-red    { background: #fde8e8; color: #b42318; }
    .badge-orange { background: #fff4e5; color: #b25e00; }
    .badge-yellow { background: #fffbe6; color: #8a6d00; }
    .badge-blue   { background: #e8f0fe; color: #1a56db; }
    .badge-purple { background: #f3e8ff; color: #6b21a8; }
    .badge-gray   { background: #f1f3f5; color: #495057; }
    .guide-card {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
        line-height: 1.7;
    }
    .step-title { font-weight: 700; font-size: 1rem; margin-bottom: 2px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def section_hint(text: str) -> None:
    st.caption(f"💡 {text}")


# --------------------------------------------------------------------------- #
# 会话状态
# --------------------------------------------------------------------------- #

if "trace_id" not in st.session_state:
    st.session_state["trace_id"] = None
if "material_id" not in st.session_state:
    st.session_state["material_id"] = MATERIAL_DEFAULT
if "notice" not in st.session_state:
    st.session_state["notice"] = None


def go_to_trace(trace_id: str) -> None:
    st.session_state["trace_id"] = trace_id


# --------------------------------------------------------------------------- #
# 侧边栏：健康状态 / 上手引导 / 重置 / 名词解释
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.title("🧭 账实对齐助手")
    st.caption("计划说有货、仓库说没货？让四个系统“把账对上”，再给出可审批的处理建议。")

    health, health_error = api("GET", "/llm/health")
    if health_error:
        st.error(health_error)
    else:
        provider = health.get("provider") or "mock"
        provider_label = PROVIDER_LABELS.get(provider, str(provider))
        st.markdown(chip(f"🧠 大模型：{provider_label}", "purple"), unsafe_allow_html=True)
        if provider != "mock" and health.get("model"):
            st.caption(f"模型：{health.get('model')}")
        if health.get("available"):
            st.caption("状态：可用 · 失败时自动降级为规则，不影响演示")
        else:
            st.warning("状态：不可用 → 自动改用规则兜底，流程仍可完成。")
        if health.get("detail"):
            st.caption(str(health["detail"]))

    st.divider()
    st.markdown("### 🚀 三步上手")
    st.markdown(
        """
        <div class="guide-card">
        <div class="step-title">1️⃣ 选择物料，运行诊断</div>
        系统会读取四个系统状态、找出矛盾，并给出建议。
        </div>
        <div class="guide-card">
        <div class="step-title">2️⃣ 采纳建议，提交审批</div>
        写操作不会自动执行，必须人工点“通过”。
        </div>
        <div class="guide-card">
        <div class="step-title">3️⃣ 查看结果和决策日志</div>
        可看执行前后对比，并针对本次判断继续追问。
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("不想一步步点？在「① 快速开始」里点「一键演示」，系统会自动走完整个流程。")

    st.divider()
    material = st.text_input(
        "演示物料",
        value=st.session_state["material_id"],
        help="内置演示物料：MAT-001（四类矛盾）、MAT-002（数据过期）、MAT-003（质检冻结）、MAT-004（无矛盾）",
    )
    if material and material != st.session_state["material_id"]:
        st.session_state["material_id"] = material.strip().upper()

    if st.button("♻️ 重置演示数据", width="stretch", help="清空模拟的库存变化，让下一轮演示回到初始状态"):
        _, reset_error = api("POST", "/dev/reset")
        st.session_state["trace_id"] = None
        st.session_state["notice"] = "演示数据已重置，可以重新开始。" if not reset_error else reset_error
        st.rerun()

    if st.session_state["trace_id"]:
        st.divider()
        st.markdown("**当前这次诊断**")
        st.caption(st.session_state["trace_id"])

    with st.expander("📖 名词解释（点开看）"):
        st.markdown(
            """
- **主矛盾**：规则判定“两个系统说的不是一回事”，例如计划说齐套、仓库说没货。
- **根因猜测**：大模型给出的可能原因，只作参考，**不会改变**主矛盾和严重度。
- **严重度**：高/中/低，由规则确定，满足条件时只会提升一次。
- **置信度**：规则校准后的可信程度，不是大模型随口说的数字。
- **主建议**：需要审批的处置动作（调拨 / 催交 / 催办 / 延后排产）。
- **辅助核查**：只读的信息确认，不改任何数据。
- **待审批**：写操作已准备好，等人点“通过”后才执行。
- **模拟更新**：演示环境不会真的改 ERP/WMS/MES/SRM 数据，只展示“如果执行会变成多少”。
            """
        )

# --------------------------------------------------------------------------- #
# 顶部提示
# --------------------------------------------------------------------------- #

st.title("供应链“账实不符”多系统对齐助手")
st.caption(
    "同一件物料，ERP 说能排产、WMS 说没货、MES 说还在生产、SRM 说供应商延迟。"
    "本工具把这些说法对齐成一条可审查的判断链，并给出可审批的处理建议。"
)

if st.session_state["notice"]:
    st.success(st.session_state["notice"])
    st.session_state["notice"] = None

tab_start, tab_decide, tab_audit = st.tabs(["① 快速开始", "② 建议与审批", "③ 决策日志与追问"])

# =========================================================================== #
# ① 快速开始
# =========================================================================== #
with tab_start:
    st.subheader("第 1 步：选择物料并运行诊断")
    section_hint("先看四个系统的“各自说法”，再让系统找出矛盾并给出建议。")

    col_action, col_language = st.columns([1, 1])
    with col_action:
        if st.button(
            "🎬 一键演示（自动跑完整流程）",
            type="primary",
            width="stretch",
            help="自动完成：运行诊断 → 采纳第一条建议 → 模拟审批通过 → 展示执行结果",
        ):
            with st.spinner("正在自动演示：读取状态 → 找矛盾 → 生成建议 → 审批 → 执行…"):
                _, reset_error = api("POST", "/dev/reset")
                if reset_error:
                    st.error(short_error(reset_error))
                else:
                    run, run_error = api(
                        "POST", "/agent/run", json={"material_id": st.session_state["material_id"], "sync": True}
                    )
                    if run_error or not run:
                        st.error(short_error(run_error or "运行失败"))
                    else:
                        trace_id = run["trace_id"]
                        go_to_trace(trace_id)
                        if run.get("recommendations"):
                            rec = run["recommendations"][0]
                            selected, select_error = api(
                                "POST", f"/agent/{trace_id}/select", json={"rec_id": rec["rec_id"]}
                            )
                            if select_error:
                                st.warning(short_error(select_error))
                            elif selected and selected.get("status") == "waiting_approval":
                                api(
                                    "POST",
                                    f"/approval/{selected['approval_request_id']}/approve",
                                    json={"approver": "演示用户"},
                                )
                        st.session_state["notice"] = "一键演示完成：已自动采纳并审批通过，结果见「② 建议与审批」和「③ 决策日志」。"
                        st.rerun()
    with col_language:
        with st.expander("💬 或者，用一句话描述问题", expanded=False):
            message = st.text_input(
                "例如：MAT-001 为什么不能排产，怎么处理？",
                key="chat_message",
                label_visibility="collapsed",
            )
            if st.button("发送给助手", width="stretch"):
                chat, chat_error = api(
                    "POST", "/agent/chat", json={"message": message, "session_id": "S-001"}
                )
                if chat_error:
                    st.error(short_error(chat_error))
                elif chat and chat.get("trace_id"):
                    go_to_trace(chat["trace_id"])
                    with st.spinner("正在理解你的问题并诊断…"):
                        poll_until_done(chat["trace_id"])
                    st.session_state["notice"] = "已按你的问题完成诊断。"
                    st.rerun()
                else:
                    st.warning(chat)

    st.divider()
    st.subheader("第 2 步：四个系统现在分别怎么说")
    section_hint("对比“计划口径”和“实物口径”的差异，这就是账实不符的来源。")

    dashboard, dashboard_error = api("GET", f"/dashboard/{st.session_state['material_id']}")
    if dashboard_error:
        st.error(short_error(dashboard_error))
        st.info("小提示：请确认后端服务已启动；如果刚启动，等几秒后点页面右上角刷新。")
    elif dashboard:
        columns = st.columns(4)
        for column, (system, info) in zip(columns, SYSTEM_INFO.items()):
            state = dashboard["systems"].get(system, {})
            freshness = state.get("source_status", "missing")
            payload = state.get("payload") or {}
            with column:
                st.markdown(f"#### {info['name']}")
                st.caption(info["meaning"])
                st.markdown(
                    chip(zh(FRESHNESS_LABELS, freshness), FRESHNESS_LABELS.get(freshness, ("", "gray"))[1]),
                    unsafe_allow_html=True,
                )
                st.caption(f"数据时间：{fmt_time(state.get('as_of'))} · {age_text(state.get('age_sec'))}")
                if payload:
                    rows = []
                    for key, label in PAYLOAD_LABELS[system].items():
                        if key not in payload:
                            continue
                        value = payload[key]
                        if key == "wip_status":
                            value = MES_STATUS_LABELS.get(str(value), value)
                        elif key == "supplier_confirm_status":
                            value = SUPPLIER_CONFIRM_LABELS.get(str(value), value)
                        elif key in {"expected_completion", "original_date", "promised_date"}:
                            value = fmt_time(value)
                        elif isinstance(value, bool):
                            value = "是" if value else "否"
                        rows.append({"指标": label, "数值": str(value)})
                    st.dataframe(rows, hide_index=True, width="stretch")
                else:
                    st.warning("该系统的数据缺失，无法参与判断。")

        st.divider()
        st.subheader("第 3 步：发现的关键矛盾")
        section_hint("这些矛盾由规则自动判定；严重度由规则给出，只有满足条件时才会提升一次。")
        conflicts = dashboard.get("conflicts") or []
        if not conflicts:
            st.success("四个系统当前没有发现矛盾。")
        for conflict in conflicts:
            severity_key = conflict.get("severity", "medium")
            severity_text, severity_color = SEVERITY_LABELS.get(severity_key, ("未知", "gray"))
            title = (
                f"{severity_text} · {zh(CONFLICT_LABELS, conflict.get('conflict_type'))} · "
                f"{localize_text(conflict.get('description'))}"
            )
            with st.expander(title, expanded=True):
                st.markdown(
                    chip(f"严重度：{severity_text}", severity_color)
                    + chip(f"证据系统：{'、'.join(conflict.get('evidence') or [])}", "blue")
                    + (
                        chip("⚠️ 数据质量警告：有系统数据过期或缺失", "orange")
                        if conflict.get("data_quality_warning")
                        else ""
                    ),
                    unsafe_allow_html=True,
                )
                st.write(f"最早可齐套时间：{fmt_time(conflict.get('earliest_available_time'))}")
                with st.expander("技术细节（原始字段）", expanded=False):
                    st.json(conflict, expanded=False)

        st.divider()
        st.subheader("这次诊断的完整结论")
        trace_id = st.session_state["trace_id"]
        if not trace_id:
            st.info("点击上方「一键演示」或「发送给助手」后，这里会展示诊断结论。")
        else:
            state, state_error = api("GET", f"/agent/{trace_id}")
            if state_error:
                st.error(short_error(state_error))
            elif state:
                status_value = state.get("status")
                st.markdown(
                    chip(zh(STATUS_LABELS, status_value), STATUS_LABELS.get(status_value, ("", "gray"))[1])
                    + chip(f"运行模式：{zh(MODE_LABELS, state.get('llm_mode'))}", "purple")
                    + chip(f"检测到 {len(state.get('conflicts') or [])} 项矛盾", "blue")
                    + chip(f"主建议 {len(state.get('recommendations') or [])} 条", "green"),
                    unsafe_allow_html=True,
                )
                st.write("")
                if state.get("conflict_hypotheses"):
                    st.markdown("**大模型根因猜测（仅作参考，不改变判断）**")
                    name_map = conflict_name_map(state)
                    for hypothesis in state["conflict_hypotheses"]:
                        st.markdown(
                            f"- {localize_text(hypothesis.get('root_cause'))}"
                            f"（对应矛盾：{name_map.get(hypothesis.get('conflict_id'), '其他矛盾')}，"
                            f"参考把握：{pct(hypothesis.get('confidence'))}）"
                        )
                st.info("下一步：去「② 建议与审批」采纳一条建议。")

# =========================================================================== #
# ② 建议与审批
# =========================================================================== #
with tab_decide:
    trace_id = st.session_state["trace_id"]
    if not trace_id:
        st.info("还没有进行中的诊断。请先到「① 快速开始」运行一次。")
        manual_trace = st.text_input("或者，输入已有的诊断编号（例如 T-20261126-0001）")
        if manual_trace:
            go_to_trace(manual_trace.strip())
            st.rerun()
    else:
        state, state_error = api("GET", f"/agent/{trace_id}")
        if state_error:
            st.error(short_error(state_error))
        else:
            status_value = state.get("status")
            st.markdown(
                chip(zh(STATUS_LABELS, status_value), STATUS_LABELS.get(status_value, ("", "gray"))[1])
                + chip(
                    f"审批状态：{zh(APPROVAL_STATUS_LABELS, state.get('approval_status'))}",
                    "blue" if state.get("approval_status") else "gray",
                )
                + chip(f"运行模式：{zh(MODE_LABELS, state.get('llm_mode'))}", "purple"),
                unsafe_allow_html=True,
            )
            section_hint(
                "先看「主建议」：这些动作会修改数据，必须审批；「辅助核查」只是查信息，不改任何数据。"
            )

            # ---- 主建议 ----
            st.markdown("### 主建议（需要审批的处置动作）")
            recommendations = state.get("recommendations") or []
            if not recommendations:
                st.warning("本次没有生成主建议。可以查看「辅助核查」或「决策日志」了解原因。")
            can_select = status_value == "waiting_selection"
            for index, rec in enumerate(recommendations, start=1):
                risk_key = rec.get("risk_level", "medium")
                risk_text, risk_color = RISK_LABELS.get(risk_key, ("未知", "gray"))
                with st.container(border=True):
                    header_left, header_right = st.columns([3, 1])
                    with header_left:
                        st.markdown(
                            f"#### {index}. {zh(ACTION_LABELS, rec.get('action_type'))}"
                        )
                        st.markdown(
                            chip(f"置信度 {pct(rec.get('confidence'))}", "green")
                            + chip(f"风险 {risk_text}", risk_color)
                            + chip("需要审批" if rec.get("requires_approval") else "无需审批", "blue")
                            + chip(zh(SOURCE_LABELS, rec.get("source")), "purple"),
                            unsafe_allow_html=True,
                        )
                    with header_right:
                        if st.button(
                            "采纳这条建议",
                            key=f"select-{rec.get('rec_id')}",
                            type="primary",
                            width="stretch",
                            disabled=not can_select,
                            help="采纳后：写操作会生成审批请求；只读核查会直接执行",
                        ):
                            selected, select_error = api(
                                "POST", f"/agent/{trace_id}/select", json={"rec_id": rec.get("rec_id")}
                            )
                            if select_error:
                                st.error(short_error(select_error))
                            else:
                                st.session_state["notice"] = (
                                    "已采纳，写操作已提交审批。请到下方「待审批」点“通过”。"
                                    if (selected or {}).get("status") == "waiting_approval"
                                    else "已采纳并执行完成。"
                                )
                                st.rerun()
                    st.write(localize_text(rec.get("description")))
                    st.caption(f"影响范围：{localize_text(rec.get('impact_scope'))} · 预期效果：{localize_text(rec.get('expected_effect'))}")
                    if rec.get("reasoning"):
                        st.caption(f"依据：{localize_text(rec.get('reasoning'))}")
                    st.caption(f"对应矛盾：{evidence_text(state, rec.get('evidence_refs'))}")
                    with st.expander("技术细节（执行哪个工具、传什么参数）", expanded=False):
                        st.json(
                            {
                                "建议编号": rec.get("rec_id"),
                                "动作类型": rec.get("action_type"),
                                "工具": zh(TOOL_LABELS, rec.get("tool_name")),
                                "参数": rec.get("tool_args"),
                                "置信度（原始）": rec.get("llm_confidence_raw"),
                            },
                            expanded=False,
                        )

            # ---- 辅助核查 ----
            st.markdown("### 辅助核查（只读，不会修改任何数据）")
            section_hint("这些建议用来确认信息，例如收货区还有多少没上架、质检冻结了多少。")
            auxiliary = state.get("auxiliary_recommendations") or []
            if not auxiliary:
                st.caption("本次没有辅助核查建议。")
            for rec in auxiliary:
                with st.container(border=True):
                    left, right = st.columns([3, 1])
                    with left:
                        st.markdown(f"#### {zh(ACTION_LABELS, rec.get('action_type'))}")
                        st.markdown(
                            chip(f"置信度 {pct(rec.get('confidence'))}", "green")
                            + chip("只读核查", "blue")
                            + chip(zh(SOURCE_LABELS, rec.get("source")), "purple"),
                            unsafe_allow_html=True,
                        )
                        st.write(localize_text(rec.get("description")))
                    with right:
                        if st.button(
                            "执行核查",
                            key=f"aux-{rec.get('rec_id')}",
                            width="stretch",
                            disabled=not can_select,
                        ):
                            selected, select_error = api(
                                "POST", f"/agent/{trace_id}/select", json={"rec_id": rec.get("rec_id")}
                            )
                            if select_error:
                                st.error(short_error(select_error))
                            else:
                                st.session_state["notice"] = "只读核查已执行完成。"
                                st.rerun()
                    with st.expander("技术细节", expanded=False):
                        st.json(rec.get("tool_args") or {}, expanded=False)

            st.divider()
            # ---- 审批区 ----
            st.markdown("### 待审批事项")
            section_hint("写操作只有在这里被“通过”后才会真正执行；拒绝或转人工都不会改动数据。")
            pending, pending_error = api("GET", "/approval/pending")
            if pending_error:
                st.error(short_error(pending_error))
            elif pending and pending.get("items"):
                for request in pending["items"]:
                    with st.container(border=True):
                        st.markdown(f"#### 🛂 {zh(ACTION_LABELS, (request.get('recommendation') or {}).get('action_type'))}")
                        recommendation = request.get("recommendation") or {}
                        st.write(localize_text(recommendation.get("description")))
                        st.caption(
                            f"审批编号：{request.get('request_id')} · "
                            f"有效期至：{fmt_time(request.get('expires_at'))} · "
                            f"参数指纹：{str(request.get('args_hash', ''))[:8]}…"
                        )
                        with st.expander("技术细节（将执行的工具与参数）", expanded=False):
                            st.json(
                                {
                                    "工具": zh(TOOL_LABELS, request.get("tool_name")),
                                    "参数": request.get("args"),
                                },
                                expanded=False,
                            )
                        col_ok, col_no, col_manual, col_cancel = st.columns(4)
                        if col_ok.button(
                            "✅ 通过并执行",
                            key=f"approve-{request.get('request_id')}",
                            type="primary",
                            width="stretch",
                        ):
                            _, approve_error = api(
                                "POST",
                                f"/approval/{request.get('request_id')}/approve",
                                json={"approver": "演示审批人"},
                            )
                            if approve_error:
                                st.error(short_error(approve_error))
                            else:
                                st.session_state["notice"] = "审批通过，已执行完毕，可在下方查看执行前后对比。"
                                st.rerun()
                        if col_no.button(
                            "🙅 拒绝",
                            key=f"reject-{request.get('request_id')}",
                            width="stretch",
                        ):
                            _, reject_error = api(
                                "POST",
                                f"/approval/{request.get('request_id')}/reject",
                                json={"reason": "演示：暂不执行"},
                            )
                            if reject_error:
                                st.error(short_error(reject_error))
                            else:
                                st.session_state["notice"] = "已拒绝该建议，未执行任何写操作。"
                                st.rerun()
                        if col_manual.button(
                            "🙋 转人工",
                            key=f"escalate-{request.get('request_id')}",
                            width="stretch",
                        ):
                            _, escalate_error = api(
                                "POST",
                                f"/approval/{request.get('request_id')}/escalate",
                                json={"reason": "演示：转人工复核"},
                            )
                            if escalate_error:
                                st.error(short_error(escalate_error))
                            else:
                                st.session_state["notice"] = "已转人工复核，未执行写操作。"
                                st.rerun()
                        if col_cancel.button(
                            "↩️ 取消审批",
                            key=f"cancel-{request.get('request_id')}",
                            width="stretch",
                        ):
                            _, cancel_error = api("POST", f"/approval/{request.get('request_id')}/cancel")
                            if cancel_error:
                                st.error(short_error(cancel_error))
                            else:
                                st.session_state["notice"] = "已取消审批，可以重新选择其他建议。"
                                st.rerun()
            else:
                st.info("当前没有待审批事项。")
                if status_value == "waiting_selection":
                    st.caption("提示：在上方「主建议」里点“采纳这条建议”，才会创建审批请求。")

            # ---- 失败重试 ----
            if status_value == "failed":
                st.error(f"执行失败：{state.get('error') or '未知原因'}")
                if st.button("🔁 重试执行", type="primary"):
                    _, retry_error = api("POST", f"/approval/{state.get('approval_request_id')}/retry")
                    if retry_error:
                        st.error(short_error(retry_error))
                    else:
                        st.session_state["notice"] = "重试成功。"
                        st.rerun()
            if status_value == "waiting_approval" and st.button("↩️ 取消当前选择，重新选建议"):
                _, cancel_error = api("POST", f"/approval/{state.get('approval_request_id')}/cancel")
                if cancel_error:
                    st.error(short_error(cancel_error))
                else:
                    st.session_state["notice"] = "已取消，请重新选择建议。"
                    st.rerun()

            # ---- 执行结果 ----
            if state.get("final_action_result"):
                st.divider()
                st.markdown("### 执行结果")
                section_hint("演示环境只做“模拟更新”，不会真的修改四个系统的数据。")
                selected = find_recommendation(state, state.get("selected_rec"))
                action_type = (selected or {}).get("action_type")
                result = state["final_action_result"]
                if action_type == "cross_warehouse_transfer":
                    st.metric("主仓实物可拣（模拟）", result.get("new_physical_available"), "已补货")
                    st.metric("其他仓可调拨（模拟）", result.get("new_other_warehouse_qty"))
                    st.caption(f"调拨单号：{result.get('transfer_id')}")
                elif action_type == "escalate_supplier":
                    st.metric("供应商新承诺交期", fmt_time(result.get("new_promised_date")))
                    st.caption(f"催办编号：{result.get('escalation_id')}")
                elif action_type == "expedite_wip":
                    st.metric("工单新预计完工", fmt_time(result.get("new_expected_completion")))
                elif action_type == "delay_schedule":
                    st.metric("订单新排产日期", fmt_time(result.get("new_schedule_date")))
                st.markdown(chip("⚠️ 模拟更新：不会回写真实系统，点侧边栏「重置演示数据」可恢复初始值", "orange"), unsafe_allow_html=True)
                with st.expander("技术细节（原始返回）", expanded=False):
                    st.json(result, expanded=False)

            if state.get("verify_result"):
                st.markdown("### 执行前后对账")
                section_hint("“是否回写”为否，表示这是演示数据，真实系统没有被修改。")
                verify_rows = []
                for system, info in SYSTEM_INFO.items():
                    entry = state["verify_result"].get(system) or {}
                    value_before = entry.get("before")
                    value_after = entry.get("after_mock")
                    if not isinstance(value_before, (int, float)):
                        value_before = fmt_time(value_before)
                    if not isinstance(value_after, (int, float)):
                        value_after = fmt_time(value_after)
                    verify_rows.append(
                        {
                            "系统": info["name"],
                            "执行前": str(value_before),
                            "预期": str(entry.get("expected", "—")),
                            "模拟执行后": str(value_after),
                            "是否回写真实系统": "是" if entry.get("written_back") else "否",
                        }
                    )
                st.dataframe(verify_rows, hide_index=True, width="stretch")
                st.caption(localize_text(state["verify_result"].get("note", "")))

# =========================================================================== #
# ③ 决策日志与追问
# =========================================================================== #
with tab_audit:
    trace_id = st.session_state["trace_id"]
    if not trace_id:
        st.info("还没有可查看的诊断记录。请先到「① 快速开始」运行一次。")
    else:
        audit, audit_error = api("GET", f"/audit/{trace_id}")
        if audit_error:
            st.error(short_error(audit_error))
        else:
            st.subheader("这次判断是怎么形成的")
            section_hint("从读取状态到复盘，每一步都可追溯；大模型调用记录默认已脱敏。")
            steps = audit.get("steps") or []
            step_names = [step.get("node") for step in steps]
            progress = min(len(steps), 8) / 8
            st.progress(progress, text=f"演示进度：{min(len(steps), 8)}/8 个环节已完成")
            st.markdown(
                " ".join(
                    chip(
                        NODE_LABELS.get(name, (name, ""))[0],
                        "green" if name in step_names else "gray",
                    )
                    for name in NODE_LABELS
                ),
                unsafe_allow_html=True,
            )
            st.write("")
            for index, step in enumerate(steps, start=1):
                node = step.get("node")
                title, meaning = NODE_LABELS.get(node, (node, ""))
                with st.expander(f"{index}. {title} — {meaning}", expanded=False):
                    output = step.get("output") or {}
                    if node == "observe":
                        st.write(f"已读取 {len(output.get('states') or {})} 个系统的状态。")
                    elif node == "detect_conflict":
                        st.write(f"检测到 {len(output.get('conflicts') or [])} 项矛盾，根因猜测 {len(output.get('conflict_hypotheses') or [])} 条。")
                    elif node == "cross_validate":
                        st.write(f"交叉验证完成，是否需要转人工：{'是' if output.get('manual_review') else '否'}。")
                    elif node == "recommend":
                        st.write(
                            f"生成主建议 {len(output.get('recommendations') or [])} 条、"
                            f"辅助核查 {len(output.get('auxiliary_recommendations') or [])} 条。"
                        )
                    elif node == "route_approval":
                        st.write(f"审批路由结果：{zh(STATUS_LABELS, output.get('status'))}。")
                    elif node == "execute_write":
                        st.write(f"执行状态：{zh(STATUS_LABELS, output.get('status'))}。")
                    elif node == "verify":
                        st.write("已生成执行前后对账结果（见「② 建议与审批」）。")
                    elif node == "reflect":
                        st.write(localize_text(output.get("summary", "")))
                    with st.expander("技术细节（原始输出）", expanded=False):
                        st.json(output, expanded=False)

            st.divider()
            st.subheader("复盘与案例记忆")
            if audit.get("summary"):
                st.success(localize_text(audit["summary"]))
            if audit.get("case_memory_refs"):
                refs = "、".join(str(ref).replace("CASE-", "") for ref in audit["case_memory_refs"])
                st.caption(f"已写入案例记忆（编号：{refs}），下次诊断时会参考，但不改变规则判断。")

            st.divider()
            st.subheader("工具调用记录")
            section_hint("每次读写都留痕；“参数指纹”用于校验审批参数与执行参数完全一致。")
            audit_rows = audit.get("audit_log") or []
            if audit_rows:
                st.dataframe(
                    [
                        {
                            "序号": index,
                            "工具": zh(TOOL_LABELS, row.get("tool")),
                            "结果": zh(TOOL_RESULT_LABELS, row.get("result_status")),
                            "耗时（毫秒）": row.get("latency_ms", "—"),
                            "参数指纹": str(row.get("args_hash", ""))[:8] + "…",
                            "错误信息": row.get("error") or "",
                        }
                        for index, row in enumerate(audit_rows, start=1)
                    ],
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.caption("本次没有工具调用记录。")

            st.markdown("**大模型调用记录**")
            section_hint("仅记录环节、状态与提示词指纹；输入输出默认脱敏。")
            llm_rows = audit.get("llm_call_log") or []
            if llm_rows:
                st.dataframe(
                    [
                        {
                            "序号": index,
                            "环节": NODE_LABELS.get(row.get("node"), (row.get("node"), ""))[0],
                            "服务": "模拟模型（离线）" if row.get("provider") == "mock" else "在线模型",
                            "状态": zh(LLM_STATUS_LABELS, row.get("status")),
                            "耗时（毫秒）": row.get("latency_ms", "—"),
                            "提示词指纹": str(row.get("prompt_hash", ""))[:8] + "…",
                        }
                        for index, row in enumerate(llm_rows, start=1)
                    ],
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.caption("本次没有大模型调用（规则兜底模式）。")

            st.divider()
            st.subheader("针对本次判断继续追问")
            section_hint("追问只读，不会修改任何数据或状态。")
            question = st.text_input(
                "你想问什么？",
                value="为什么「计划齐套 vs 实物无货」是“高”严重度？",
                key="ask_question",
            )
            if st.button("🔍 提问", type="primary"):
                answer, ask_error = api("POST", f"/audit/{trace_id}/ask", json={"question": question})
                if ask_error:
                    st.error(short_error(ask_error))
                else:
                    st.markdown("#### 回答")
                    st.write(localize_text(answer.get("answer")))
                    # 把证据编号映射成中文矛盾名称，避免页面上出现英文编号
                    detected: list[dict[str, Any]] = []
                    for step in steps:
                        if step.get("node") == "detect_conflict":
                            detected = (step.get("output") or {}).get("conflicts") or []
                    name_map = {
                        item.get("conflict_id"): zh(CONFLICT_LABELS, item.get("conflict_type"))
                        for item in detected
                    }
                    refs = [name_map.get(ref, "其他矛盾") for ref in (answer.get("evidence_refs") or [])]
                    st.caption(
                        f"依据：{'、'.join(refs) if refs else '本次判断记录'} · 只读问答，未修改任何状态"
                    )
            st.caption("提示：追问基于本次诊断的审计记录，回答不会改动助手状态。")
