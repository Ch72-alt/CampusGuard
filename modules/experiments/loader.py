"""Load verified experimental tables from the historical course projects."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ..integration.config import SystemConfig


def read_csv(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"实验结果文件不存在：{path}")
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="gbk")


def read_json(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"实验结果文件不存在：{path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_helmet_results(config: SystemConfig) -> dict[str, pd.DataFrame]:
    """Load HelmetML main, fold, aligned/no-align and mini-ImageNet tables."""

    root = config.fewshot_root
    aligned_dir = root / "results" / "member_B" / "tables_aligned_v2"
    no_align_dir = root / "results" / "member_B" / "tables_no_align"
    paired_dir = root / "results" / "member_B" / "paired_adapter_audit"
    return {
        "main_aligned": read_csv(aligned_dir / "表B2_四轮平均主表.csv"),
        "main_no_align": read_csv(no_align_dir / "表B2_四轮平均主表.csv"),
        "fold_accuracy": read_csv(aligned_dir / "表B3_逐折Accuracy.csv"),
        "fold_details": read_csv(aligned_dir / "表B1_逐折逐shot完整指标.csv"),
        "long_average": read_csv(aligned_dir / "作图数据_四轮平均.csv"),
        "paired_shot": read_csv(paired_dir / "paired_A5_shot_bootstrap.csv"),
        "paired_overall": read_csv(paired_dir / "paired_A5_overall_bootstrap.csv"),
        "paired_fold_win_tie_loss": read_csv(
            paired_dir / "paired_A5_fold_win_tie_loss.csv"
        ),
        "finetune_comparison": read_csv(
            root / "results" / "member_A_finetune" / "comparison" / "overall_summary.csv"
        ),
        "finetune_fold_summary": read_csv(
            root / "results" / "member_A_finetune" / "comparison" / "fold_summary.csv"
        ),
        "mini_imagenet": read_csv(
            root / "results" / "member_C" / "report" / "表C1_miniImageNet主结果.csv"
        ),
        "member_a_baselines": read_csv(
            root / "results" / "member_A" / "baselines_test" / "summary.csv"
        ),
        "helmet_data_stats": read_csv(
            root / "results" / "member_A" / "helmetml_unique_statistics.csv"
        ),
    }


def load_other_report_results(config: SystemConfig) -> dict[str, Any]:
    """Load first/second/third-report summary tables and metrics."""

    legacy = config.legacy_root
    yolo = read_json(legacy / "outputs" / "evaluation" / "ebike_metrics.json")
    yolo_training = read_csv(
        legacy / "outputs" / "train" / "ebike_v10n" / "results.csv"
    )
    hybrid = read_csv(
        legacy
        / "paper_figures"
        / "figure_inputs"
        / "test_final_comparison.csv"
    )
    kg_final = read_csv(legacy / "audit_pack" / "final_test_summary.csv")
    kg_baseline_all = read_csv(
        legacy / "kg_results" / "tables" / "baseline_summary_all.csv"
    )
    kg_test = kg_baseline_all[
        kg_baseline_all["split"].astype(str).str.lower() == "test"
    ].copy()
    return {
        "yolo_metrics": yolo,
        "yolo_training": yolo_training,
        "hybrid_proxy": hybrid,
        "kg_final": kg_final,
        "kg_baseline_test": kg_test,
    }


def load_all_results(config: SystemConfig) -> dict[str, Any]:
    return {
        "helmet": load_helmet_results(config),
        "other": load_other_report_results(config),
    }

