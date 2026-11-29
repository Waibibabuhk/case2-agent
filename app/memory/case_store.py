"""案例记忆存储（说明书 §9.6）。

约束：仅 Agent 终态（completed/rejected/escalated/failed）写入；检索结果只作参考，
绝不改变规则判定（conflict/severity/审批路由）。
"""

from __future__ import annotations

import json
from datetime import datetime

from app.db import connect
from app.memory.embeddings import cosine_similarity, embed_text
from app.models.domain import CaseMemory
from app.utils.timeutils import now_utc


class CaseStore:
    """SQLite 案例记忆（embedding 可选，默认用确定性哈希向量）。"""

    def __init__(self, *, enabled: bool = True, top_k: int = 3) -> None:
        self.enabled = enabled
        self.top_k = top_k

    # ---- 写入（仅终态） ----
    def save(self, memory: CaseMemory) -> CaseMemory:
        if not self.enabled:
            return memory
        embedding = memory.embedding or embed_text(f"{memory.material_id} {' '.join(memory.conflict_types)} {memory.summary}")
        with connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO case_memory"
                " (case_id, material_id, conflict_types, selected_action, outcome, summary, embedding_json, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    memory.case_id,
                    memory.material_id,
                    json.dumps(memory.conflict_types, ensure_ascii=False),
                    memory.selected_action,
                    memory.outcome,
                    memory.summary,
                    json.dumps(embedding),
                    memory.created_at.isoformat(),
                ),
            )
        memory.embedding = embedding
        return memory

    # ---- 检索（recommend 前 top-k） ----
    def search(self, material_id: str, *, conflict_types: list[str] | None = None) -> list[CaseMemory]:
        if not self.enabled:
            return []
        with connect() as conn:
            rows = conn.execute(
                "SELECT * FROM case_memory WHERE material_id = ? ORDER BY created_at DESC LIMIT 50",
                (material_id,),
            ).fetchall()
        if not rows:
            return []

        query_text = f"{material_id} {' '.join(conflict_types or [])}"
        query_vec = embed_text(query_text)
        scored: list[tuple[float, CaseMemory]] = []
        for row in rows:
            try:
                embedding = json.loads(row["embedding_json"]) if row["embedding_json"] else []
            except ValueError:
                embedding = []
            score = cosine_similarity(query_vec, embedding) if embedding else 0.0
            memory = CaseMemory(
                case_id=row["case_id"],
                material_id=row["material_id"],
                conflict_types=json.loads(row["conflict_types"]),
                selected_action=row["selected_action"],
                outcome=row["outcome"],
                summary=row["summary"],
                embedding=embedding or None,
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            scored.append((score, memory))
        scored.sort(key=lambda item: (item[0], item[1].created_at), reverse=True)
        return [memory for _score, memory in scored[: self.top_k]]

    def list_all(self) -> list[CaseMemory]:
        with connect() as conn:
            rows = conn.execute("SELECT * FROM case_memory ORDER BY created_at DESC").fetchall()
        return [
            CaseMemory(
                case_id=row["case_id"],
                material_id=row["material_id"],
                conflict_types=json.loads(row["conflict_types"]),
                selected_action=row["selected_action"],
                outcome=row["outcome"],
                summary=row["summary"],
                embedding=None,
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        ]

    def build_memory(
        self,
        *,
        material_id: str,
        conflict_types: list[str],
        selected_action: str | None,
        outcome: str,
        summary: str,
        case_id: str | None = None,
    ) -> CaseMemory:
        now = now_utc()
        return CaseMemory(
            case_id=case_id or f"CASE-{now.strftime('%Y%m%d')}-{now.strftime('%H%M%S')}",
            material_id=material_id,
            conflict_types=conflict_types,
            selected_action=selected_action,
            outcome=outcome,  # type: ignore[arg-type]
            summary=summary,
            embedding=embed_text(f"{material_id} {' '.join(conflict_types)} {summary}"),
            created_at=now,
        )
