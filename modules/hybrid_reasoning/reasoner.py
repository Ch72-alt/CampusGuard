"""Risk reasoning and conservative auxiliary-evidence review."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..integration.config import SystemConfig
from ..integration.legacy import get_symbol
from ..perception.roi_extractor import box_iou


REASONING_VIEW_ORDER = (
    ("hybrid", "混合选择性决策（最终）"),
    ("rule", "确定性规则 R01–R06"),
    ("bn", "贝叶斯网络（BN）"),
    ("ds", "D-S 证据理论"),
    ("compare", "全部推理方法并行对比"),
)


def build_reasoning_views(parallel_result: dict[str, Any]) -> dict[str, Any]:
    """Expose the four parallel course-report-2 views without changing results.

    The original system computes deterministic rules, BN and D-S in parallel,
    then applies the selective hybrid decision. Selecting a view in CampusGuard
    only chooses what to inspect; it never changes the evidence or recomputes a
    different final decision.
    """

    rule = parallel_result.get("rule_result") or {}
    hybrid = parallel_result.get("hybrid_final_decision") or {}
    riders = [
        row
        for row in (parallel_result.get("rider_results") or [])
        if isinstance(row, dict)
    ]
    heads = [
        row
        for row in (parallel_result.get("head_results") or [])
        if isinstance(row, dict)
    ]

    bn_rows = []
    ds_rows = []
    for scope, items in (("候选骑行者", riders), ("头盔检测框", heads)):
        for index, item in enumerate(items, 1):
            bn = item.get("bn") or {}
            ds = item.get("ds") or {}
            row_base = {
                "范围": scope,
                "编号": index,
                "样本": item.get("sample_id") or f"{scope}{index}",
                "YOLO状态": item.get("helmet_status"),
                "置信度": item.get("helmet_confidence"),
            }
            bn_rows.append(
                {
                    **row_base,
                    "BN可用": bool(bn.get("available")),
                    "未戴概率": bn.get("prob_no_helmet"),
                    "佩戴概率": bn.get("prob_with_helmet"),
                    "原因": bn.get("reason"),
                }
            )
            ds_rows.append(
                {
                    **row_base,
                    "D-S可用": bool(ds.get("available")),
                    "未戴Bel": ds.get("bel_no_helmet"),
                    "未戴Pl": ds.get("pl_no_helmet"),
                    "佩戴Bel": ds.get("bel_with_helmet"),
                    "佩戴Pl": ds.get("pl_with_helmet"),
                    "未知质量": ds.get("m_unknown"),
                    "冲突K": ds.get("conflict_k"),
                    "强制复核": bool(ds.get("forced_review")),
                    "校准可靠性q": ds.get("calibrated_q"),
                }
            )

    comparison = [
        {
            "方法/模型": "确定性规则",
            "本次输出": {
                "level": rule.get("level"),
                "fired_rules": rule.get("fired_rules") or [],
            },
            "状态": "已运行" if rule else "未返回",
            "定位": "规则条件与可解释门控",
        },
        {
            "方法/模型": "贝叶斯网络（BN）",
            "本次输出": {
                "available": sum(bool(row["BN可用"]) for row in bn_rows),
                "total": len(bn_rows),
            },
            "状态": "已运行" if bn_rows else "无可评估证据",
            "定位": "后验概率审阅",
        },
        {
            "方法/模型": "D-S 证据理论",
            "本次输出": {
                "available": sum(bool(row["D-S可用"]) for row in ds_rows),
                "total": len(ds_rows),
            },
            "状态": "已运行" if ds_rows else "无可评估证据",
            "定位": "Belief/Plausibility与未知质量",
        },
        {
            "方法/模型": "选择性混合决策",
            "本次输出": {
                "level": hybrid.get("level"),
                "decision_basis": hybrid.get("decision_basis") or [],
            },
            "状态": "已运行" if hybrid else "未返回",
            "定位": "规则约束下的最终风险/复核",
        },
    ]
    return {
        "available_views": [
            {"id": view_id, "label": label}
            for view_id, label in REASONING_VIEW_ORDER
        ],
        "rule": {
            "level": rule.get("level"),
            "fired_rules": rule.get("fired_rules") or [],
            "reasons": rule.get("reasons") or [],
            "facts": rule.get("facts") or {},
            "derivation_trace": rule.get("derivation_trace") or [],
        },
        "bn": {
            "available_count": sum(bool(row["BN可用"]) for row in bn_rows),
            "total_count": len(bn_rows),
            "rows": bn_rows,
        },
        "ds": {
            "available_count": sum(bool(row["D-S可用"]) for row in ds_rows),
            "total_count": len(ds_rows),
            "rows": ds_rows,
        },
        "hybrid": hybrid,
        "comparison": comparison,
        "note": (
            "原始工程并行运行规则、BN与D-S，再由混合决策统合；"
            "BN与D-S使用同一YOLO观测，不视为独立证据源。"
        ),
    }


class HybridRiskReasoner:
    """Call the report-2/report-3 verified parallel reasoning pipeline."""

    def __init__(
        self,
        config: SystemConfig,
        *,
        bn_params: dict[str, Any] | None = None,
        ds_params: dict[str, Any] | None = None,
    ):
        self.config = config
        self.bn_params = bn_params
        self.ds_params = ds_params

    def load(self) -> None:
        if self.bn_params is not None and self.ds_params is not None:
            return
        loader = get_symbol(
            self.config, "reasoning.pipeline", "load_pipeline_models"
        )
        bn, ds = loader(str(self.config.bn_params), str(self.config.ds_params))
        self.bn_params, self.ds_params = bn, ds

    def predict(
        self,
        v3_result: dict[str, Any],
        *,
        image_id: str,
        campus_scene: bool,
        high_conf: float = 0.55,
        source_id: str = "campusguard_report3_v3",
    ) -> dict[str, Any]:
        self.load()
        runner = get_symbol(
            self.config, "reasoning.pipeline", "run_reasoning_pipeline"
        )
        result = runner(
            v3_result,
            bn_params=self.bn_params,
            ds_params=self.ds_params,
            campus_scene=campus_scene,
            image_id=image_id,
            high_conf=high_conf,
            source_id=source_id,
            hybrid_enabled=True,
        )
        result["reasoning_views"] = build_reasoning_views(result)
        return result


def _fewshot_state(row: dict[str, Any]) -> str | None:
    label = row.get("predicted_label")
    if label == 0:
        return "with_helmet"
    if label == 1:
        return "without_helmet"
    return None


def assess_fewshot_agreement(
    parallel_result: dict[str, Any],
    fewshot_result: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare optional few-shot evidence with the calibrated YOLO status.

    A disagreement can only add a review flag. It cannot promote a frame to
    high risk and cannot overwrite BN/D-S values calibrated on YOLO evidence.
    """

    hybrid = parallel_result.get("hybrid_final_decision") or {}
    official_level = str(hybrid.get("level") or "待复核")
    fewshot_result = fewshot_result or {"status": "skipped", "predictions": []}
    successful = [
        row
        for row in (fewshot_result.get("predictions") or [])
        if isinstance(row, dict)
        and row.get("status") == "ok"
        and _fewshot_state(row) is not None
    ]
    comparisons = []
    mismatches = []
    for rider in parallel_result.get("rider_results") or []:
        helmet = rider.get("helmet")
        if not isinstance(helmet, dict) or not helmet.get("box"):
            continue
        best_row = None
        best_iou = 0.0
        for row in successful:
            box = row.get("original_box") or row.get("box")
            if not box:
                continue
            score = box_iou(helmet["box"], box)
            if score > best_iou:
                best_iou, best_row = score, row
        if best_row is None or best_iou < 0.50:
            continue
        official_state = str(rider.get("helmet_status") or "unknown")
        auxiliary_state = _fewshot_state(best_row)
        comparison = {
            "sample_id": rider.get("sample_id"),
            "official_state": official_state,
            "fewshot_state": auxiliary_state,
            "box_iou": round(best_iou, 4),
            "agreement": (
                None
                if official_state not in {"with_helmet", "without_helmet"}
                else official_state == auxiliary_state
            ),
            "reliability": float(best_row.get("correct_score", 0.0)),
        }
        comparisons.append(comparison)
        if comparison["agreement"] is False:
            mismatches.append(comparison)

    if official_level == "未发现明确违规" and mismatches:
        integrated_level = "待复核"
    else:
        integrated_level = official_level
    reasons = list(hybrid.get("review_reasons") or [])
    if mismatches:
        reasons.append(
            f"{len(mismatches)}条小样本状态与YOLO观测不一致，已触发辅助复核"
        )
    return {
        "policy_version": "fewshot-aux-review-v1",
        "fewshot_status": fewshot_result.get("status", "skipped"),
        "official_level": official_level,
        "integrated_level": integrated_level,
        "fewshot_overrode_official_risk": False,
        "comparison_count": len(comparisons),
        "agreement_count": sum(row["agreement"] is True for row in comparisons),
        "mismatch_count": len(mismatches),
        "comparisons": comparisons,
        "review_reasons": reasons,
        "needs_review": bool(hybrid.get("needs_review")) or bool(mismatches),
    }


def load_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))

