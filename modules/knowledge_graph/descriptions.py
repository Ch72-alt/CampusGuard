"""Human-readable Chinese descriptions for knowledge-graph entities."""

from __future__ import annotations

from typing import Any, Mapping


STATIC_DESCRIPTIONS = {
    "RISK:none": "未发现明确风险（仅表示当前已观测证据未支持违规结论）",
    "RISK:helmet_missing": "未佩戴头盔风险候选",
    "ACTION:no_action": "当前证据下无需采取进一步自动处置动作",
    "ACTION:safety_reminder": "建议向相关人员发出校园安全提醒",
    "ACTION:manual_review": "建议转人工复核",
    "REVIEW:missing_evidence": "缺少可归属的头盔或头部证据，需要人工复核",
    "REVIEW:low_confidence": "关键检测置信度不足，需要人工复核",
    "REVIEW:hybrid_review": "混合推理认为证据不足、冲突或无法可靠判定，需要人工复核",
    "OBS:with_helmet": "观测类型：头盔佩戴状态为“佩戴头盔”",
    "OBS:without_helmet": "观测类型：头盔佩戴状态为“未佩戴头盔”",
    "OBS:unknown": "观测类型：头盔状态未知",
    "OBS:missing_head": "观测类型：缺少头部或头盔证据",
    "RULE:R01": "R01：高风险未戴头盔规则",
    "RULE:R02": "R02：记录佩戴头盔正向证据规则",
    "RULE:R03": "R03：证据不足或状态冲突的复核规则",
    "RULE:R04": "R04：未归属头盔证据复核规则",
    "RULE:R05": "R05：未确认校园场景时暂停风险推断的规则",
    "RULE:R06": "R06：未形成可靠人车关联时的复核规则",
}


def describe_entity(
    node_id: str,
    node_type: str | None = None,
    attrs: Mapping[str, Any] | None = None,
) -> str:
    """Return a concise Chinese explanation for a graph node ID."""

    raw = str(node_id)
    if raw in STATIC_DESCRIPTIONS:
        return STATIC_DESCRIPTIONS[raw]

    attrs = attrs or {}
    kind = node_type or attrs.get("type") or ""
    if kind == "Scene" or raw.startswith("S_") and ":" not in raw:
        return f"动态校园场景“{raw}”：由当前输入画面的事实构建"
    if kind == "PersonCandidate":
        return f"人员候选“{raw}”：系统从人员检测框生成的候选实体"
    if kind == "VehicleCandidate":
        return f"车辆候选“{raw}”：候选人员通过几何关系关联到的两轮车"
    if kind == "HeadEvidence":
        return f"头部/头盔证据“{raw}”：检测模型输出的头部区域观测"
    if kind == "ObservationType":
        return f"观测类型“{raw}”：由头部证据映射出的状态类别"
    if kind == "RiskCandidate":
        return f"风险候选“{raw}”：由观测和领域规则推导出的风险类别"
    if kind == "ReviewReason":
        return f"复核原因“{raw}”：系统无法自动形成确定结论的原因"
    if kind == "ActionRecommendation":
        return f"处置建议“{raw}”：与当前证据和风险类别对应的建议动作"
    if kind == "Rule":
        return f"专家规则“{raw}”：用于约束或解释当前推理的安全规则"
    return f"图谱实体“{raw}”"


def describe_entities(
    node_ids: list[str],
    nodes: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Describe a list of answer IDs, optionally using serialized node metadata."""

    by_id = {
        str(row.get("id")): row
        for row in (nodes or [])
        if isinstance(row, dict) and row.get("id")
    }
    result = []
    for node_id in node_ids:
        row = by_id.get(str(node_id), {})
        result.append(
            {
                "id": str(node_id),
                "type": str(row.get("type") or ""),
                "description": describe_entity(
                    str(node_id),
                    row.get("type"),
                    row,
                ),
            }
        )
    return result

