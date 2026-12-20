"""Read-only helpers for episode-level HelmetML difference cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


METHODS = ("A0", "A1", "A2", "A3", "A4", "A5")


def typical_episode_table(
    fewshot_root: Path,
    *,
    fold: int,
    shot: int,
) -> pd.DataFrame:
    """Find real episodes where at least one A1–A5 method beats A0."""

    path = (
        fewshot_root
        / "results"
        / "member_B"
        / "ablation_test_aligned_v2"
        / "episode_results.csv"
    )
    data = pd.read_csv(path, encoding="utf-8-sig")
    subset = data[
        (pd.to_numeric(data["fold"], errors="coerce") == int(fold))
        & (pd.to_numeric(data["shot"], errors="coerce") == int(shot))
    ].copy()
    pivot = subset.pivot_table(
        index="episode_id",
        columns="method",
        values="accuracy",
        aggfunc="mean",
    )
    rows = []
    for episode_id, row in pivot.iterrows():
        values = {method: float(row.get(method, float("nan"))) for method in METHODS}
        best_method = max(METHODS[1:], key=lambda method: values.get(method, -1.0))
        best_value = values[best_method]
        a0_value = values["A0"]
        rows.append(
            {
                "episode_id": int(episode_id),
                "A0": a0_value,
                "最佳校准方法": best_method,
                "最佳Accuracy": best_value,
                "提升(pp)": (best_value - a0_value) * 100,
                "方法间跨度(pp)": (
                    max(values.values()) - min(values.values())
                )
                * 100,
                **values,
            }
        )
    table = pd.DataFrame(rows)
    table = table[table["提升(pp)"] > 1e-9].copy()
    table = table.sort_values(
        ["提升(pp)", "方法间跨度(pp)", "episode_id"],
        ascending=[False, False, True],
    )
    return table


def load_episode_record(
    fewshot_root: Path,
    *,
    fold: int,
    shot: int,
    episode_id: int,
) -> dict[str, Any]:
    path = (
        fewshot_root
        / "data"
        / "manifests"
        / "episodes"
        / "test"
        / f"fold{int(fold)}_2way_{int(shot)}shot.jsonl"
    )
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row.get("episode_id", -1)) == int(episode_id):
                return row
    raise KeyError(f"未找到 Episode：fold={fold}, shot={shot}, id={episode_id}")


def episode_method_metrics(
    fewshot_root: Path,
    *,
    fold: int,
    shot: int,
    episode_id: int,
) -> pd.DataFrame:
    path = (
        fewshot_root
        / "results"
        / "member_B"
        / "ablation_test_aligned_v2"
        / "episode_results.csv"
    )
    data = pd.read_csv(path, encoding="utf-8-sig")
    subset = data[
        (pd.to_numeric(data["fold"], errors="coerce") == int(fold))
        & (pd.to_numeric(data["shot"], errors="coerce") == int(shot))
        & (pd.to_numeric(data["episode_id"], errors="coerce") == int(episode_id))
    ].copy()
    columns = [
        column
        for column in (
            "method",
            "accuracy",
            "macro_f1",
            "incorrect_recall",
            "missed_incorrect_rate",
        )
        if column in subset.columns
    ]
    return subset[columns].sort_values("method").reset_index(drop=True)

