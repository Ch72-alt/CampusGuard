"""Matplotlib figures for the CampusGuard experiment dashboard."""

from __future__ import annotations

import math
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
BLUE = "#4f80ae"
ORANGE = "#d18c45"
GREEN = "#3c9272"
PURPLE = "#8b68a6"
RED = "#c85a53"


def _style(ax, title, ylabel=None, *, title_pad=None):
    kwargs = {"fontsize": 12, "fontweight": "bold"}
    if title_pad is not None:
        kwargs["pad"] = title_pad
    ax.set_title(title, **kwargs)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def helmet_metric_chart(long_average: pd.DataFrame, metric: str, title: str, ylabel: str):
    table = long_average.pivot(index="method", columns="shot_label", values=metric)
    table = table.reindex(["A0", "A1", "A2", "A3", "A4", "A5"])
    if metric in {"accuracy", "macro_f1", "incorrect_recall", "fnr"}:
        table = table * 100
    x = np.arange(len(table.index))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.2, 3.8), dpi=140)
    left = ax.bar(x - width / 2, table["1-shot"], width, label="1-shot", color=ORANGE)
    right = ax.bar(x + width / 2, table["5-shot"], width, label="5-shot", color=BLUE)
    ax.set_xticks(x, table.index)
    _style(ax, title, ylabel, title_pad=27)
    ax.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
    )
    for bars in (left, right):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{bar.get_height():.2f}",
                ha="center",
                fontsize=7.5,
            )
    fig.tight_layout()
    return fig


def helmet_delta_chart(main_aligned: pd.DataFrame):
    x = np.arange(len(main_aligned))
    width = 0.34
    one = pd.to_numeric(main_aligned["1shot_相对A0提升(pp)"], errors="coerce")
    five = pd.to_numeric(main_aligned["5shot_相对A0提升(pp)"], errors="coerce")
    fig, ax = plt.subplots(figsize=(8.2, 3.8), dpi=140)
    ax.bar(x - width / 2, one, width, label="1-shot ΔA0", color=ORANGE)
    ax.bar(x + width / 2, five, width, label="5-shot ΔA0", color=BLUE)
    ax.axhline(0, color="#334155", linewidth=0.9)
    ax.set_xticks(x, main_aligned["方法"])
    _style(ax, "HelmetML 相对 A0 的 Accuracy 增量", "百分点（pp）", title_pad=27)
    ax.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
    )
    fig.tight_layout()
    return fig


def helmet_fold_heatmaps(fold_accuracy: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=140)
    for ax, column, title in zip(
        axes,
        ("1shot_Accuracy", "5shot_Accuracy"),
        ("1-shot 逐折 Accuracy（%）", "5-shot 逐折 Accuracy（%）"),
    ):
        table = fold_accuracy.pivot(index="目标类型", columns="方法", values=column)
        table = table.reindex(["Full-Face", "Half-Face", "Modular", "Off-Road"])
        table = table[["A0", "A1", "A2", "A3", "A4", "A5"]] * 100
        image = ax.imshow(table.values, cmap="Blues", aspect="auto")
        ax.set_xticks(range(table.shape[1]), table.columns)
        ax.set_yticks(range(table.shape[0]), ["全盔", "半盔", "揭面盔", "越野盔"])
        ax.set_title(title, fontweight="bold")
        threshold = np.nanmean(table.values)
        for row in range(table.shape[0]):
            for col in range(table.shape[1]):
                value = table.values[row, col]
                ax.text(
                    col,
                    row,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    color="white" if value > threshold else "#17324d",
                    fontsize=7.5,
                )
        fig.colorbar(image, ax=ax, fraction=0.036, pad=0.03)
    fig.tight_layout()
    return fig


def fold_win_loss_chart(win_loss_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), dpi=140, sharey=True)
    for ax, shot in zip(axes, (1, 5)):
        subset = win_loss_df[
            pd.to_numeric(win_loss_df["shot"], errors="coerce") == shot
        ].copy()
        subset = subset.set_index("method").reindex(["A1", "A2", "A3", "A4", "A5"])
        bottom = np.zeros(len(subset))
        for column, label, color in (
            ("Win", "Win", GREEN),
            ("Tie", "Tie", "#b8c2cc"),
            ("Loss", "Loss", RED),
        ):
            values = subset[column].astype(float).values
            ax.bar(subset.index, values, bottom=bottom, label=label, color=color)
            bottom += values
        ax.set_ylim(0, 4.6)
        ax.set_title(f"{shot}-shot 相对 A0 的逐 Fold 胜负", fontweight="bold")
        ax.set_ylabel("Fold 数量")
        ax.grid(axis="y", alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    return fig


def paired_alignment_chart(paired_shot: pd.DataFrame):
    table = paired_shot[
        paired_shot["metric"].isin(
            ["accuracy", "macro_f1", "incorrect_recall", "missed_incorrect_rate"]
        )
    ].copy()
    label_map = {
        "accuracy": "Accuracy",
        "macro_f1": "Macro-F1",
        "incorrect_recall": "错误类召回",
        "missed_incorrect_rate": "错误类漏判",
    }
    table["指标"] = table["metric"].map(label_map)
    x_labels = [f"{row['shot']}-shot\n{row['指标']}" for _, row in table.iterrows()]
    delta = table["aligned_minus_noalign_pp"].astype(float)
    low = delta - table["ci95_low_pp"].astype(float)
    high = table["ci95_high_pp"].astype(float) - delta
    fig, ax = plt.subplots(figsize=(11.2, 4.2), dpi=140)
    ax.bar(
        range(len(table)),
        delta,
        color=[ORANGE if int(s) == 1 else BLUE for s in table["shot"]],
        alpha=0.9,
    )
    ax.errorbar(
        range(len(table)),
        delta,
        yerr=np.vstack([low, high]),
        fmt="none",
        ecolor="#263746",
        capsize=3,
        linewidth=1.1,
    )
    ax.axhline(0, color="#263746", linewidth=0.9)
    ax.set_xticks(range(len(table)), x_labels, fontsize=7.5)
    _style(ax, "A5 aligned_v2 − no-align 配对差值（95% Bootstrap CI）", "百分点（pp）")
    fig.tight_layout()
    return fig


def finetune_delta_chart(finetune: pd.DataFrame):
    table = finetune.copy()
    table["label"] = table.apply(
        lambda row: f"{int(row['shot'])}-shot\n{row['method']}",
        axis=1,
    )
    values = table["accuracy_delta_mean"].astype(float) * 100
    fig, ax = plt.subplots(figsize=(7.8, 3.6), dpi=140)
    bars = ax.bar(
        table["label"],
        values,
        color=[ORANGE if int(s) == 1 else BLUE for s in table["shot"]],
    )
    ax.axhline(0, color="#263746", linewidth=0.9)
    _style(ax, "逐折微调相对预训练特征的 Accuracy 变化", "百分点（pp）")
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + (0.05 if value >= 0 else -0.12),
            f"{value:+.2f}",
            ha="center",
            fontsize=8,
        )
    fig.tight_layout()
    return fig


def mini_imagenet_chart(mini: pd.DataFrame):
    methods = ["Linear", "A0", "A1", "A2", "A3", "A4", "A5", "DC", "MAML"]
    table = mini.pivot(index="method", columns="shot", values="accuracy").reindex(methods)
    table = table * 100
    x = np.arange(len(table.index))
    width = 0.34
    fig, ax = plt.subplots(figsize=(10.8, 4.2), dpi=140)
    ax.bar(x - width / 2, table[1], width, label="1-shot", color=ORANGE)
    ax.bar(x + width / 2, table[5], width, label="5-shot", color=BLUE)
    ax.set_xticks(x, table.index)
    _style(ax, "mini-ImageNet 5-way 独立小样本对照", "Accuracy（%）", title_pad=27)
    ax.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
    )
    fig.tight_layout()
    return fig


def hybrid_metric_chart(hybrid: pd.DataFrame):
    selected = hybrid[
        hybrid["method"].isin(
            ["observation_only", "rule_confidence_only", "full_hybrid_proxy"]
        )
    ].copy()
    metrics = [
        ("coverage_on_matched", "覆盖率"),
        ("decided_accuracy", "自动判定准确率"),
        ("high_risk_recall_with_review_as_missed", "高风险召回"),
        ("high_risk_precision", "高风险精确率"),
    ]
    x = np.arange(len(metrics))
    width = 0.25
    colors = [BLUE, ORANGE, GREEN]
    fig, ax = plt.subplots(figsize=(8.8, 3.9), dpi=140)
    for i, (_, row) in enumerate(selected.iterrows()):
        values = [float(row[key]) * 100 for key, _ in metrics]
        ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=row["method"],
            color=colors[i % len(colors)],
        )
    ax.set_xticks(x, [label for _, label in metrics])
    _style(
        ax,
        "混合推理选择性策略：准确率—覆盖率权衡",
        "百分比（%）",
        title_pad=27,
    )
    ax.set_ylim(0, 110)
    ax.legend(
        frameon=False,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.14),
    )
    fig.tight_layout()
    return fig


def hybrid_counts_chart(hybrid: pd.DataFrame):
    selected = hybrid[
        hybrid["method"].isin(
            ["observation_only", "rule_confidence_only", "full_hybrid_proxy"]
        )
    ].copy()
    fields = ["tp", "fp", "fn_decided", "tn", "review_positive", "review_negative"]
    labels = ["TP", "FP", "FN", "TN", "复核(正)", "复核(负)"]
    colors = [GREEN, RED, ORANGE, BLUE, PURPLE, "#a8b3bd"]
    bottom = np.zeros(len(selected))
    fig, ax = plt.subplots(figsize=(8.6, 4.0), dpi=140)
    for field, label, color in zip(fields, labels, colors):
        values = selected[field].astype(float).values
        ax.bar(selected["method"], values, bottom=bottom, label=label, color=color)
        bottom += values
    _style(ax, "混合推理 103 个代理头盔框的决策构成", "数量")
    ax.tick_params(axis="x", rotation=12)
    ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    return fig


def kg_baseline_chart(kg_test: pd.DataFrame):
    x = np.arange(len(kg_test))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.8, 3.7), dpi=140)
    ax.bar(
        x - width / 2,
        kg_test["mean_expanded_states"],
        width,
        label="平均扩展状态",
        color=BLUE,
    )
    ax.bar(
        x + width / 2,
        kg_test["mean_examined_edges"],
        width,
        label="平均检查边",
        color=ORANGE,
    )
    ax.set_xticks(x, kg_test["algorithm"].str.upper())
    _style(ax, "知识图谱冻结 Test：搜索开销", "平均数量")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def kg_runtime_chart(kg_final: pd.DataFrame):
    data = kg_final.sort_values("mean_runtime_ms")
    fig, ax = plt.subplots(figsize=(8.8, 4.0), dpi=140)
    ax.barh(data["method"], data["mean_runtime_ms"], color=[BLUE, ORANGE, GREEN, PURPLE, RED][: len(data)])
    ax.set_xscale("log")
    _style(ax, "知识图谱冻结 Test：平均运行时间（对数刻度）", "毫秒（ms）")
    for index, value in enumerate(data["mean_runtime_ms"]):
        ax.text(
            float(value) * 1.12,
            index,
            f"{float(value):.2f}",
            va="center",
            fontsize=8,
        )
    fig.tight_layout()
    return fig


def yolo_training_chart(results: pd.DataFrame):
    data = results.copy()
    data.columns = [str(column).strip() for column in data.columns]
    epoch = pd.to_numeric(data["epoch"], errors="coerce")
    fig, ax = plt.subplots(figsize=(9.0, 3.9), dpi=140)
    for column, label, color in [
        ("metrics/precision(B)", "Precision", BLUE),
        ("metrics/recall(B)", "Recall", ORANGE),
        ("metrics/mAP50(B)", "mAP@0.5", GREEN),
        ("metrics/mAP50-95(B)", "mAP@0.5:0.95", PURPLE),
    ]:
        ax.plot(epoch, pd.to_numeric(data[column], errors="coerce") * 100, label=label, color=color)
    ax.set_xlabel("Epoch")
    _style(ax, "头盔 YOLOv10 训练过程验证指标", "百分比（%）")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    return fig


def yolo_metrics_chart(yolo_metrics: dict):
    labels = ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"]
    values = [
        float(yolo_metrics["precision"]) * 100,
        float(yolo_metrics["recall"]) * 100,
        float(yolo_metrics["mAP50"]) * 100,
        float(yolo_metrics["mAP50_95"]) * 100,
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.8), dpi=140)
    bars = ax.bar(labels, values, color=[BLUE, BLUE, GREEN, "#90a2b2"])
    _style(ax, "头盔 YOLOv10 测试集指标", "百分比（%）")
    ax.set_ylim(0, 85)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.2,
            f"{value:.2f}",
            ha="center",
            fontsize=9,
        )
    fig.tight_layout()
    return fig


def helmet_data_quality_chart(stats: pd.DataFrame):
    data = stats.copy()
    names = {
        "full-face": "全盔",
        "half-face": "半盔",
        "modular": "揭面盔",
        "off-road": "越野盔",
    }
    data["标签"] = data.apply(
        lambda row: f"{names.get(row['helmet_type'], row['helmet_type'])}\n"
        + ("错误" if int(row["wear_label"]) == 1 else "正确"),
        axis=1,
    )
    x = np.arange(len(data))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 3.8), dpi=140)
    ax.bar(x - width / 2, data["original_count"], width, label="原始", color=ORANGE)
    ax.bar(x + width / 2, data["sha256_unique"], width, label="SHA256去重后", color=BLUE)
    ax.set_xticks(x, data["标签"], fontsize=7.5)
    _style(ax, "HelmetML 原始数据与 SHA256 去重后数量", "图片数")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig

