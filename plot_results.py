"""运行 python -m plot_results，从 outputs 读取训练与测试结果，生成报告图表；加 --samples 绘制原图示例。"""

import argparse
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
    if handles:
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
    best = int(accuracy.argmax()) + 1
    ax.axvline(best, ls="--", color="#40505D", zorder=0)
    ax.text(best + (.15 if best < 9 else -.15), 1.08, f"Selected Epoch {best}",
            ha="left" if best < 9 else "right")
    ax.set(xlabel="Epoch", ylabel="Cross-Entropy Loss", xticks=EPOCHS, ylim=(0, 1.2))
    save(fig, model.lower() + "-loss", lines)

    plot_validation(model, runs, selected)


def plot_validation(model, runs, selected):
    """按对照变量分组。VGG16 的 09 组改变读图方式。"""
    panels = {
        "ResNet50": [("Learning Rate", "123"), ("Batch Size", "24"),
                     ("Optimizer", "25"), ("Adam Learning Rate", "56")],
        "VGG16": [("Learning Rate", "123"), ("Optimizer", "34"),
                  ("Weight Decay", "25"), ("Dropout", "367"),
                  ("Batch Size", "38"), ("Image Reading", "79")],
    }[model]
    fig, axes = plt.subplots(len(panels) // 2, 2, figsize=(12, 3.25 * len(panels) / 2),
                             layout="constrained")
    for ax, (title, ids) in zip(axes.flat, panels):
        for digit, color, marker in zip(ids, (BLUE, ORANGE, "#37755F"), "os^"):
            key = "0" + digit
            values = runs[key][2]
            ax.plot(EPOCHS, values, marker=marker, ms=4, color=color, label=key)
            if key == selected:
                peak = values.argmax()
                ax.scatter(peak + 1, values[peak], s=110, facecolors="none",
                           edgecolors="black", zorder=4)
        ax.set(title=title, xticks=EPOCHS, xlabel="Epoch", ylabel="Accuracy")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", ls=":", alpha=.5)
        ax.legend(ncol=len(ids), fontsize=11, loc="lower right", columnspacing=.7)
    fig.suptitle(f"{model} Validation Accuracy by Run", fontsize=21, weight="bold")
    save(fig, model.lower() + "-validation", [])


def evaluation_dir(model):
    return OUTPUTS / f"{model.lower()}-{SELECTED[model]}" / "evaluation-test"


def plot_confusion(model):
    with (evaluation_dir(model) / "confusion_matrix.csv").open(encoding="utf-8-sig") as f:
        header, *rows = csv.reader(f)
    if header[1:] != list(LABELS) or [r[0] for r in rows] != list(LABELS):
        raise ValueError("混淆矩阵类别顺序错误")
    matrix = np.array([r[1:] for r in rows], dtype=int)
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=55)
    fig.colorbar(image, ax=ax, shrink=.8, label="Images")
    ax.set(xticks=range(12), yticks=range(12), yticklabels=CLASSES,
           xlabel="Predicted Class", ylabel="True Class")
    ax.set_xticklabels(CLASSES, rotation=40, ha="right")
    ax.set_title(model + " Confusion Matrix", weight="bold", pad=12)
    for (i, j), n in np.ndenumerate(matrix):
        if n:
            ax.text(j, i, str(n), ha="center", va="center",
                    color="white" if n > 27 else "#152D45")
    save(fig, model.lower() + "-confusion", [])


def plot_pipeline(name, title, stages):
    """每行从左到右，按编号表示处理顺序。"""
    fig, ax = plt.subplots(figsize=(12, 3.8))
    fig.subplots_adjust(left=.01, right=.99, bottom=.02, top=.8)
    ax.set_axis_off()
    fig.suptitle(title, fontsize=21, weight="bold")
    for i, text in enumerate(stages):
        row, col = divmod(i, 4)
        x, y = .125 + .25 * col, .76 - .51 * row
        ax.add_patch(plt.Rectangle((x-.108, y-.2), .216, .4, fc="#EFF5FA", ec=BLUE))
        ax.text(x, y, f"{i+1:02}   {text}", ha="center", va="center", fontsize=14)
        if col < 3:
            ax.annotate("", (x+.143, y), (x+.107, y), arrowprops={"arrowstyle": "->"})
    save(fig, name, [])


def plot_diagrams():
    plot_pipeline("network-stages", "ResNet50 and VGG16: Feature Extraction",
                  ["ResNet50 Stem\n7 × 7 + Max Pool", "Residual Blocks\n3 + 4 + 6 + 3",
                   "Global Avg Pool\n2,048 Features", "Linear Layer\n12 Scores",
                   "VGG16 Blocks\n2 + 2 + 3 + 3 + 3", "After Five Pools\n512 × 7 × 7",
                   "Hidden Layers\n4,096 → 4,096", "Linear Layer\n12 Scores"])
    plot_pipeline("training-flow", "Training and Model Selection",
                  ["ImageNet\nInitialization", "Replace Head\n12 Outputs",
                   "Train One Epoch\nCross-Entropy", "Validate\n650 Images",
                   "Save If Better\nRepeat 3–5", "Compare Runs\nBest Accuracy",
                   "Test Both Models\n660 Images", "Report Metrics\nAnalyze Errors"])
    plot_pipeline("web-flow", "Image Classification in the Web Application",
                  ["Upload Image", "Check File", "Convert to RGB", "Crop & Normalize",
                   "Shared Tensor", "Two CNNs\nIndependent", "Softmax\nTop 3 per Model", "Display Results"])


def plot_samples():
    """仅图像示例依赖清洗数据集；增强示意固定随机种子。"""
    import random
    import paddle
    from paddle.vision import transforms as T
    from core.preprocessing import load_rgb

    folder = ROOT / "datasets/signs_clean"
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.5), layout="constrained")
    for ax, label, title in zip(axes.flat, LABELS, CLASSES):
        path = next(p for p in sorted((folder / "train" / label).iterdir())
                    if p.suffix.lower() in (".jpg", ".png", ".jpeg"))
        ax.imshow(load_rgb(path))
        ax.set_title(title, fontsize=15)
        ax.axis("off")
    save(fig, "class-samples", [])

    random.seed(42)
    np.random.seed(42)
    paddle.seed(42)
    source = load_rgb(ROOT / "demo/examples/03-tiger.jpg")
    # 为展示翻转效果，此处强制翻转，实际训练概率为 0.5。
    transforms = [("Original", lambda x: x), ("Random Resized Crop", T.RandomResizedCrop(224)),
                  ("Horizontal Flip", T.RandomHorizontalFlip(1.0)),
                  ("Color Jitter", T.ColorJitter(.2, .2, .2, .1))]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), layout="constrained")
    for ax, (title, transform) in zip(axes, transforms):
        ax.imshow(transform(source.copy()))
        ax.set_title(title, fontsize=15)
        ax.axis("off")
    save(fig, "augmentation", [])

    predictions = []
    for model in SELECTED:
        with (evaluation_dir(model) / "predictions.csv").open(encoding="utf-8-sig") as f:
            predictions.append({row["image"]: row for row in csv.DictReader(f)})
    names = dict(zip(LABELS, CLASSES))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), layout="constrained")
    cases = ["ratt/00000004.jpg", "ratt/00000167.jpg", "dragon/00000212.jpg", "ox/00000013.jpg"]
    for ax, case in zip(axes.flat, cases):
        path = folder / "test" / case
        a, b = [p[path.relative_to(ROOT).as_posix()] for p in predictions]
        ax.imshow(load_rgb(path))
        ax.set_title(f"True: {names[a['true_label']]}   /   {path.stem}\n"
                     f"ResNet50: {names[a['predicted_label']]}    VGG16: {names[b['predicted_label']]}",
                     fontsize=14)
        ax.axis("off")
    save(fig, "prediction-cases", [])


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", action="store_true", help="使用清洗后的图片生成样本、增强和预测示例")
    args = parser.parse_args()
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
        plot_confusion(model)
    plot_diagrams()
    if args.samples:
        plot_samples()
    plot_comparison(scores)
    plot_comparison(recalls, per_class=True)


if __name__ == "__main__":
    main()
