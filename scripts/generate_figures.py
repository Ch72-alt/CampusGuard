"""Generate figures used in the CampusGuard course paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 7.2), dpi=180)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    def box(x, y, w, h, title, body, color):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.04,rounding_size=0.15",
            linewidth=1.5,
            edgecolor=color,
            facecolor=color,
            alpha=0.12,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2,
            y + h * 0.68,
            title,
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            color="#17324d",
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            body,
            ha="center",
            va="center",
            fontsize=9.5,
            color="#263b4a",
            linespacing=1.35,
        )

    def arrow(x1, y1, x2, y2, dashed=False):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=15,
                linewidth=1.4,
                linestyle="--" if dashed else "-",
                color="#4c677d",
                connectionstyle="arc3,rad=0",
            )
        )

    box(0.25, 4.75, 2.0, 1.25, "图片 / 视频帧", "OpenCV读取\n帧号与时间戳", "#2878b5")
    box(2.75, 4.75, 2.35, 1.25, "YOLOv10 感知", "道路模型＋头盔模型\n人员 / 车辆 / 头盔", "#2d8f6f")
    box(5.6, 4.75, 2.35, 1.25, "V3 空间关联", "去重、头部归属\n冲突与歧义保留", "#2d8f6f")
    box(8.45, 4.75, 3.05, 1.25, "可选 HelmetML", "Helmet ROI → ResNet12\nA0–A5小样本辅助", "#9b6b9e")

    box(1.0, 2.55, 3.0, 1.3, "规则、BN 与 D-S", "R01–R06 / 贝叶斯后验\nD-S 信念 / 阈值审阅", "#d17a22")
    box(4.6, 2.55, 3.0, 1.3, "选择性混合决策", "高风险优先\n不足或冲突 → 待复核", "#d17a22")
    box(8.2, 2.55, 3.3, 1.3, "小样本一致性复核", "只比较、不覆盖\n冲突仅增加复核标记", "#9b6b9e")

    box(2.15, 0.45, 3.15, 1.25, "动态场景事实", "Scene / Person / Vehicle\nHeadEvidence / Review", "#5b7f95")
    box(5.95, 0.45, 3.15, 1.25, "领域知识图谱", "静态三元组∪场景图\nNetworkX MultiDiGraph", "#5b7f95")
    box(9.5, 0.45, 2.0, 1.25, "路径与导出", "A*＋Guard\nJSON / CSV / 页面", "#397a6b")

    arrow(2.25, 5.37, 2.75, 5.37)
    arrow(5.10, 5.37, 5.60, 5.37)
    arrow(7.95, 5.37, 8.45, 5.37)
    arrow(6.78, 4.75, 3.1, 3.85)
    arrow(9.95, 4.75, 9.85, 3.85)
    arrow(4.0, 3.2, 4.6, 3.2)
    arrow(7.6, 3.2, 8.2, 3.2, dashed=True)
    arrow(6.1, 2.55, 4.1, 1.7)
    arrow(9.0, 2.55, 7.6, 1.7, dashed=True)
    arrow(5.3, 1.08, 5.95, 1.08)
    arrow(9.1, 1.08, 9.5, 1.08)

    ax.text(
        0.25,
        6.4,
        "CampusGuard 多层次智能推理链路",
        fontsize=19,
        fontweight="bold",
        color="#17324d",
    )
    ax.text(
        0.25,
        6.06,
        "视觉证据、概率审阅、小样本辅助复核与图谱解释保持职责边界",
        fontsize=10.5,
        color="#52697a",
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig1_architecture.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def module_metrics() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=180)
    yolo_labels = ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"]
    yolo_values = [65.90, 71.29, 72.07, 43.28]
    colors = ["#3f78a8", "#3f78a8", "#2f8c6e", "#93a6b4"]
    bars = axes[0].bar(yolo_labels, yolo_values, color=colors, width=0.64)
    axes[0].set_ylim(0, 85)
    axes[0].set_ylabel("百分比（%）")
    axes[0].set_title("YOLOv10 头盔检测测试指标", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.22)
    for bar, value in zip(bars, yolo_values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.4,
            f"{value:.2f}",
            ha="center",
            fontsize=9,
        )

    methods = ["A0", "A2", "A3", "A4"]
    one_shot = [54.10, 54.11, 54.37, 54.09]
    five_shot = [60.85, 61.41, 61.14, 61.40]
    x = np.arange(len(methods))
    width = 0.34
    b1 = axes[1].bar(x - width / 2, one_shot, width, label="1-shot", color="#d18c45")
    b2 = axes[1].bar(x + width / 2, five_shot, width, label="5-shot", color="#4f80ae")
    axes[1].set_xticks(x, methods)
    axes[1].set_ylim(45, 68)
    axes[1].set_ylabel("四折平均 Accuracy（%）")
    axes[1].set_title("HelmetML 2-way 小样本结果", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.22)
    axes[1].legend(frameon=False, loc="upper left")
    for bars in (b1, b2):
        for bar in bars:
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.25,
                f"{bar.get_height():.2f}",
                ha="center",
                fontsize=8,
            )
    fig.suptitle("模块独立实验结果与统计口径", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_module_metrics.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def graph_metrics() -> None:
    fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=180)
    algorithms = ["BFS", "固定A*", "MCTS"]
    expanded = [3.8, 3.8, 2.9]
    examined = [5.0, 5.0, 7.9]
    x = np.arange(len(algorithms))
    width = 0.34
    b1 = ax.bar(x - width / 2, expanded, width, label="平均扩展状态", color="#4f80ae")
    b2 = ax.bar(x + width / 2, examined, width, label="平均检查边数", color="#d18c45")
    ax.set_xticks(x, algorithms)
    ax.set_ylim(0, 9.2)
    ax.set_ylabel("数量")
    ax.set_title("知识图谱冻结 Test：搜索开销对比（10题）", fontweight="bold")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)
    for bars in (b1, b2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.15,
                f"{bar.get_height():.1f}",
                ha="center",
                fontsize=9,
            )
    ax.text(
        0.01,
        -0.22,
        "注：三种算法在该 Test 上的问答 Gold 一致率均为 10/10；该指标不是现实风险识别准确率。",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#5c6c78",
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig3_graph_metrics.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def demo_timings() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 4.8), dpi=180)
    stages = ["视觉检测与关联", "混合风险推理", "知识图谱", "端到端"]
    without = [17286.60, 118.16, 1759.60, 19164.45]
    with_fs = [15664.43, 41.50, 1063.26, 27343.80]
    y = np.arange(len(stages))
    height = 0.34
    bars_without = ax.barh(
        y - height / 2,
        without,
        height,
        label="不启用小样本",
        color="#4f80ae",
    )
    bars_with = ax.barh(
        y + height / 2,
        with_fs,
        height,
        label="启用5-shot A0（含HelmetML）",
        color="#9b6b9e",
    )
    ax.set_xscale("log")
    ax.set_yticks(y, stages)
    ax.invert_yaxis()
    ax.set_xlabel("首次运行耗时（ms，对数刻度）")
    ax.set_title("真实图片完整链路冒烟：首次运行阶段耗时", fontweight="bold")
    ax.grid(axis="x", alpha=0.22, which="both")
    fig.legend(
        handles=[bars_without, bars_with],
        labels=["不启用小样本", "启用5-shot A0（含HelmetML）"],
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=2,
    )
    ax.text(
        0.01,
        -0.34,
        "注：首次运行包含模型与模块加载；启用小样本时 HelmetML 单独耗时 10574.49 ms。",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#5c6c78",
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(OUT / "fig4_demo_timings.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    module_metrics()
    graph_metrics()
    demo_timings()
    print(f"figures written to {OUT}")

