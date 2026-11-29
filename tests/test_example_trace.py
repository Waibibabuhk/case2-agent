"""示例 Trace 一致性验收测试（说明书 §13 / §14「示例 Trace 与模型一致」/ §17.11）。

`tests/fixtures/example_trace.json` 由真实运行导出（POST /agent/run(sync) → select R-001 →
approve → runtime.resume_after_decision），本轮测试只读取该文件并做结构与契约校验：

- 可被 Pydantic 反序列化（normalize_state）；
- conflicts 非空、仅含 6 种白名单类型，hypothesis.conflict_id 均引用真实 conflict；
- Recommendation.tool_args 与 ApprovalRequest.args 的 args_hash 完全一致（§6.5 三处一致）；
- 终态 completed、final_action_result 含 new_*、verify_result 标注未回写。
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from app.agent.args_builder import validate_tool_args
from app.agent.serialization import normalize_state
from app.models.domain import (
    CONFLICT_TYPES,
    ApprovalRequest,
    Conflict,
    ConflictHypothesis,
    MaterialState,
    Recommendation,
    SourceStatus,
    TaskSpec,
)
from app.models.tools import TOOL_SPECS
from app.utils.hashutils import args_hash

EXAMPLE_PATH = Path(__file__).resolve().parent / "fixtures" / "example_trace.json"
MATERIAL = "MAT-001"
EXPECTED_NODES = [
    "observe",
    "detect_conflict",
    "cross_validate",
    "recommend",
    "route_approval",
    "execute_write",
    "verify",
    "reflect",
]


@pytest.fixture(scope="module")
def example() -> dict[str, Any]:
    assert EXAMPLE_PATH.exists(), f"缺少示例 Trace 文件: {EXAMPLE_PATH}"
    with EXAMPLE_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def state(example: dict[str, Any]) -> dict[str, Any]:
    return normalize_state(example["state"])


@pytest.fixture(scope="module")
def approval_request(example: dict[str, Any]) -> ApprovalRequest:
    return ApprovalRequest.model_validate(example["approval_request"])


# --------------------------------------------------------------------------- #
# 文件级结构
# --------------------------------------------------------------------------- #


def test_example_document_structure(example: dict[str, Any]):
    assert set(example) >= {"trace_id", "state", "approval_request", "generated_at", "material_id"}
    assert example["material_id"] == MATERIAL
    assert re.fullmatch(r"T-\d{8}-\d{4}", example["trace_id"])
    assert re.fullmatch(r"TASK-\d{8}-\d{4}", example["state"]["task_id"])
    generated_at = datetime.fromisoformat(example["generated_at"])
    assert generated_at.tzinfo is not None
    assert example["provider"] == "mock"
    # 文件必须是纯 JSON 可序列化结构（导出时已用 to_jsonable）。
    assert json.loads(json.dumps(example, ensure_ascii=False)) == example


def test_example_state_deserializes_with_domain_models(state: dict[str, Any], example: dict[str, Any]):
    assert state["trace_id"] == example["trace_id"]
    assert state["status"] == "completed"
    assert state["material_id"] == MATERIAL
    assert state["llm_mode"] in {"llm", "rule_fallback"}

    task_spec = state["task_spec"]
    assert isinstance(task_spec, TaskSpec)
    assert task_spec.material_id == MATERIAL
    assert task_spec.intent.value == "diagnose"

    states = state["states"]
    assert set(states) == {"ERP", "WMS", "MES", "SRM"}
    for system, material_state in states.items():
        assert isinstance(material_state, MaterialState)
        assert material_state.system == system
        assert material_state.source_status in {SourceStatus.FRESH, SourceStatus.STALE, SourceStatus.MISSING}
        assert "as_of" not in material_state.payload  # §6.2：payload 不得包含 as_of

    last_updated = state["last_updated_at"]
    assert isinstance(last_updated, datetime) and last_updated.tzinfo is not None
    assert state["summary"]
    assert state["case_memory_refs"]


# --------------------------------------------------------------------------- #
# 冲突与归因（§6.6 第 6 条 / §13 / §17.11）
# --------------------------------------------------------------------------- #


def test_example_conflicts_non_empty_and_whitelisted(state: dict[str, Any]):
    conflicts = state["conflicts"]
    assert isinstance(conflicts, list) and conflicts
    assert all(isinstance(conflict, Conflict) for conflict in conflicts)

    by_type = {conflict.conflict_type: conflict for conflict in conflicts}
    assert set(by_type) == {
        "planned_vs_physical",
        "wip_not_ready",
        "supplier_delay_unreflected",
        "reservation_mismatch",
    }
    assert set(by_type) <= set(CONFLICT_TYPES)
    assert by_type["planned_vs_physical"].severity.value == "high"
    for conflict_type, conflict in by_type.items():
        assert conflict.conflict_id == f"C-{conflict_type}-{MATERIAL}"
        assert conflict.material_id == MATERIAL
        assert conflict.description
        assert conflict.evidence
        assert {evidence.system for evidence in conflict.evidence} <= {"ERP", "WMS", "MES", "SRM"}


def test_example_hypotheses_reference_valid_conflicts(state: dict[str, Any]):
    conflict_ids = {conflict.conflict_id for conflict in state["conflicts"]}
    hypotheses = state["conflict_hypotheses"]
    assert isinstance(hypotheses, list) and hypotheses
    assert all(isinstance(hypothesis, ConflictHypothesis) for hypothesis in hypotheses)
    for hypothesis in hypotheses:
        assert hypothesis.conflict_id in conflict_ids
        assert 0.0 <= hypothesis.confidence <= 1.0
        assert hypothesis.root_cause
    # §13 示例：MAT-001 至少有一条 LLM 归因。
    assert any(hypothesis.source == "llm" for hypothesis in hypotheses)


# --------------------------------------------------------------------------- #
# 建议与审批的 args_hash 三处一致（§6.5 / §17.4 / §17.11）
# --------------------------------------------------------------------------- #


def test_example_recommendations_are_executable(state: dict[str, Any]):
    conflict_ids = {conflict.conflict_id for conflict in state["conflicts"]}
    recommendations = state["recommendations"]
    auxiliary = state["auxiliary_recommendations"]

    assert isinstance(recommendations, list) and len(recommendations) >= 2
    assert all(isinstance(rec, Recommendation) for rec in recommendations + auxiliary)
    assert [rec.rec_id for rec in recommendations] == [f"R-{index:03d}" for index in range(1, len(recommendations) + 1)]

    for rec in recommendations:
        assert rec.read_only is False
        assert rec.requires_approval is True
        assert rec.tool_name in TOOL_SPECS
        assert rec.tool_args
        validate_tool_args(rec.action_type, rec.tool_args)  # 参数通过目标工具 input_schema
        assert rec.evidence_refs and set(rec.evidence_refs) <= conflict_ids
        assert 0.0 <= rec.confidence <= 1.0
        # 置信度只能来自规则校准（≤ 1.0），且 risk_level 由 9.4 白名单给出。
        assert rec.risk_level in {"low", "medium", "high"}
        assert TOOL_SPECS[rec.tool_name].read_only is False

    for rec in auxiliary:
        assert rec.read_only is True
        assert rec.requires_approval is False
        assert rec.tool_name in TOOL_SPECS
        assert TOOL_SPECS[rec.tool_name].read_only is True

    # 主列表不得混入只读核查（§16）。
    assert not ({rec.action_type for rec in recommendations} & {rec.action_type for rec in auxiliary})


def test_example_selected_action_args_hash_consistent(
    state: dict[str, Any], approval_request: ApprovalRequest, example: dict[str, Any]
):
    selected_rec_id = state["selected_rec"]
    assert selected_rec_id and selected_rec_id == example["selected_rec"]
    all_recs = list(state["recommendations"]) + list(state["auxiliary_recommendations"])
    selected = next(rec for rec in all_recs if rec.rec_id == selected_rec_id)
    assert selected.read_only is False

    # 审批请求必须是同一 trace、同一已选建议、同一工具与参数。
    assert approval_request.trace_id == state["trace_id"]
    assert approval_request.request_id == state["approval_request_id"]
    assert approval_request.status == "approved"
    assert approval_request.execution_state == "used"
    assert approval_request.tool_name == selected.tool_name
    assert approval_request.args == selected.tool_args
    assert approval_request.recommendation.rec_id == selected_rec_id

    # §6.5 / §17.11：Recommendation.tool_args 与 ApprovalRequest.args 的 args_hash 完全一致。
    recommendation_hash = args_hash(selected.tool_name, selected.tool_args)
    request_hash = args_hash(approval_request.tool_name, approval_request.args)
    assert approval_request.args_hash == recommendation_hash == request_hash
    assert approval_request.evidence
    evidence_ids = {item["conflict_id"] for item in approval_request.evidence}
    assert evidence_ids <= {conflict.conflict_id for conflict in state["conflicts"]}


# --------------------------------------------------------------------------- #
# 执行结果 / 对账 / 步骤（§13 / §17.5-6）
# --------------------------------------------------------------------------- #


def test_example_final_action_result_and_verify_result(state: dict[str, Any]):
    result = state["final_action_result"]
    assert isinstance(result, dict)
    assert result["ok"] is True
    assert result["trace_id"] == state["trace_id"]
    assert result["transfer_id"] == "TR-3001"
    assert result["new_physical_available"] == 40
    assert result["new_other_warehouse_qty"] == 0

    verify_result = state["verify_result"]
    assert isinstance(verify_result, dict)
    assert set(verify_result) >= {"WMS", "ERP", "MES", "SRM", "note"}
    for system in ("WMS", "ERP", "MES", "SRM"):
        entry = verify_result[system]
        assert set(entry) >= {"before", "expected", "after_mock", "written_back"}
        assert entry["written_back"] is False
    assert verify_result["WMS"]["before"] == 0
    assert verify_result["WMS"]["after_mock"] == 40
    assert "未回写" in verify_result["note"]
    assert state["approval_status"] == "approved"


def test_example_steps_match_state_machine(state: dict[str, Any]):
    steps = state["trace"]
    assert isinstance(steps, list)
    assert [step["node"] for step in steps] == EXPECTED_NODES
    for step in steps:
        assert isinstance(step.get("output"), dict)

    # §12.2 终态映射：completed ↔ approved（执行成功）。
    assert state["status"] == "completed"
    assert state["route_kind"] == "pending"
    assert state["selected_rec"] == "R-001"
