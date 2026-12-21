"""运行 python -m plot_results，从 outputs 读取训练与测试结果，生成六张图。"""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from core.common import LABELS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
SELECTED = {"ResNet50": "02", "VGG16": "07"}
FIGS = ROOT / "docs/figs"
BLUE, ORANGE, GRAY = "#1263A4", "#CE590D", "#A2ACB6"
EPOCHS = np.arange(1, 11)
CLASSES = "Rat Ox Tiger Rabbit Dragon Snake Horse Goat Monkey Rooster Dog Pig".split()


def training_records(model):
    """按实验编号读取统一的逐轮记录。"""
    runs = {}
    for directory in sorted(OUTPUTS.glob(f"{model.lower()}-[0-9][0-9]")):
        path = directory / "history.csv"
        with path.open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if [int(row["epoch"]) for row in rows] != EPOCHS.tolist():
            raise ValueError(f"{path} 应包含第 1 至 10 轮的完整记录")
        fields = ("train_loss", "val_loss", "val_accuracy")
        number = directory.name.split("-")[-1]
        runs[number] = np.array([[float(row[key]) for row in rows] for key in fields])
    return runs


def test_results():
    """按模型和类别的固定顺序提取整体指标及逐类召回率。"""
    scores, recalls = [], []
    for model, number in SELECTED.items():
        directory = OUTPUTS / f"{model.lower()}-{number}"
        path = directory / "evaluation-test" / "metrics.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        classes = {row["label"]: row for row in report["per_class"]}
        if set(classes) != set(LABELS) or any(r["support"] != 55 for r in classes.values()):
            raise ValueError(f"{path} 与本次实验的十二类测试集不符")
        scores.append([report[key] for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")])
        recalls.append([classes[label]["recall"] for label in LABELS])
    return np.array(scores), np.array(recalls)


def chart(title, panels=1):
    fig, axes = plt.subplots(1, panels, figsize=(12, 6.75), squeeze=False)
    fig.subplots_adjust(left=.095, right=.968, bottom=.145, top=.785, wspace=.24)
    fig.suptitle(title, y=.97, fontsize=23, weight="bold")
    for ax in axes[0]:
        ax.grid(axis="y", linestyle="--", color="#D8DEE4")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
    return fig, axes[0]


def save(fig, name, handles):
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .91),
               ncol=len(handles), frameon=False)
    fig.savefig(FIGS / f"{name}.png", dpi=300)
    plt.close(fig)


def plot_training(model, selected):
    runs = training_records(model)
    train, valid, accuracy = runs[selected]
    fig, (ax,) = chart(f"{model} Training and Validation Loss")
    lines = []
    for y, color, label in [(train, BLUE, "Training"), (valid, ORANGE, "Validation")]:
        lines += ax.plot(EPOCHS, y, "o-", lw=2.5, color=color, label=f"{label} · Run {selected}")
    ax.set(xlabel="Epoch", ylabel="Cross-Entropy Loss", xticks=EPOCHS, ylim=(0, 1.2))
    save(fig, model.lower() + "-loss", lines)

    # 左图保留全部实验，右图放大高准确率区间，避免低起点压缩曲线。
    fig, axes = chart(f"{model} Validation Accuracy", 2)
    best = int(accuracy.argmax())
    for ax in axes:
        for key, (_, _, values) in runs.items():
            if key != selected:
                other, = ax.plot(EPOCHS, values, color=GRAY, lw=1.35, label="Other Runs")
        main, = ax.plot(EPOCHS, accuracy, "o-", color=BLUE, lw=2.5, label=f"Run {selected}")
        point, = ax.plot(best + 1, accuracy[best], "o", color=ORANGE, ms=10,
                         label=f"Selected Epoch {best + 1} · {accuracy[best]:.2%}")
        ax.set(xlabel="Epoch", xticks=EPOCHS, xlim=(.7, 10.3))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set(title=f"All {len(runs)} Runs", ylabel="Accuracy")
    axes[1].set(title="High-Accuracy Range", ylim=(.90, .97), yticks=np.arange(.90, .971, .01))
    save(fig, model.lower() + "-validation", [main, other, point])


def plot_comparison(values, per_class=False):
    # 每类测试图均为 55 张，逐类柱顶显示正确张数，整体指标显示百分比。
    labels = CLASSES if per_class else ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    title = "Per-Class Recall Comparison" if per_class else "Model Performance Comparison"
    fig, (ax,) = chart(title)
    x = np.arange(len(labels))
    bars = []
    for y, shift, name, color in zip(values, [-.19, .19], SELECTED, [BLUE, ORANGE]):
        group = ax.bar(x + shift, y, .36, color=color, label=name)
        text = [str(round(v * 55)) if per_class else f"{v:.2%}" for v in y]
        ax.bar_label(group, labels=text, padding=4, fontsize=12 if per_class else 15)
        bars.append(group)
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 1.1), ylabel="Recall" if per_class else "Score")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.margins(x=.02)
    if per_class:
        ax.tick_params(axis="x", labelsize=12)
        ax.set_xlabel("Numbers above bars show correct predictions out of 55 images per class.", labelpad=13)
    save(fig, "per-class-recall" if per_class else "model-performance", bars)


def main():
    scores, recalls = test_results()
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": ["Times New Roman", "DejaVu Serif"] if any(
            f.name == "Times New Roman" for f in matplotlib.font_manager.fontManager.ttflist
        ) else ["DejaVu Serif"],
        "font.size": 14, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": GRAY, "axes.labelpad": 9, "axes.titlesize": 15,
    })
    for model, number in SELECTED.items():
        plot_training(model, number)
    plot_comparison(scores)
    plot_comparison(recalls, per_class=True)


if __name__ == "__main__":
    main()
