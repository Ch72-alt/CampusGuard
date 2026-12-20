"""Versioned data contracts shared by CampusGuard modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class FrameResult:
    schema_version: str
    frame_id: int
    image_id: str
    timestamp_seconds: float | None = None
    source: dict[str, Any] = field(default_factory=dict)
    detection: dict[str, Any] = field(default_factory=dict)
    association: dict[str, Any] = field(default_factory=dict)
    fewshot: dict[str, Any] = field(default_factory=dict)
    risk: dict[str, Any] = field(default_factory=dict)
    auxiliary_review: dict[str, Any] = field(default_factory=dict)
    knowledge: dict[str, Any] = field(default_factory=dict)
    final_result: dict[str, Any] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_final(
    *,
    v3: dict[str, Any],
    parallel: dict[str, Any],
    fewshot: dict[str, Any],
    auxiliary: dict[str, Any],
    knowledge: dict[str, Any],
) -> dict[str, Any]:
    rule = parallel.get("rule_result") or {}
    hybrid = parallel.get("hybrid_final_decision") or {}
    roads = v3.get("roads") or []
    persons = sum(
        str(item.get("class_name", "")).strip().lower() == "person"
        for item in roads
        if isinstance(item, dict)
    )
    vehicles = sum(
        str(item.get("class_name", "")).strip().lower()
        in {"bicycle", "motorcycle"}
        for item in roads
        if isinstance(item, dict)
    )
    action_answers = sorted(
        {
            answer
            for query in knowledge.get("queries") or []
            if str(query.get("status")) == "found"
            and str(query.get("question", "")).startswith("4跳")
            for answer in (query.get("answer_entity_ids") or [])
            if str(answer).startswith("ACTION:")
        }
    )
    return {
        "person_count": persons,
        "vehicle_count": vehicles,
        "helmet_box_count": len(v3.get("helmets") or []),
        "rider_candidate_count": len(v3.get("riders") or []),
        "fired_rules": list(rule.get("fired_rules") or []),
        "rule_level": rule.get("level"),
        "official_risk_level": hybrid.get("level"),
        "integrated_level": auxiliary.get("integrated_level", hybrid.get("level")),
        "needs_review": bool(auxiliary.get("needs_review")),
        "fewshot_status": fewshot.get("status", "skipped"),
        "fewshot_mismatch_count": int(auxiliary.get("mismatch_count", 0)),
        "reasoning_path_count": int(knowledge.get("found_query_count", 0)),
        "recommended_actions": action_answers,
        "disclaimer": "结果是候选预警或复核线索，不是现实身份认定或执法结论。",
    }

