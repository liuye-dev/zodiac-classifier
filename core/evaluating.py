"""训练验证与独立评估共用的评估循环、分类指标和结果导出。"""

import csv

import numpy as np
import paddle

from .common import LABELS, LABELS_CHINESE, project_path, save_json


@paddle.no_grad()
def evaluate(model, loader):
    """返回整体指标，以及按加载顺序排列的真实标签和预测标签。"""
    model.eval()
    y_true = []
    y_pred = []
    total_loss = 0.0

    for images, labels in loader:
        labels = labels.reshape([-1])
        logits = model(images)

        # 交叉熵默认返回批次均值，按实际批次大小加权。
        loss = paddle.nn.functional.cross_entropy(logits, labels)
        total_loss += loss.item() * images.shape[0]

        # Softmax 不改变分数排序，直接取分数最高的类别。
        predictions = logits.argmax(axis=1)
        y_true.extend(labels.tolist())
        y_pred.extend(predictions.tolist())

    # 汇总所有样本后计算指标，避免直接平均各批次的 F1。
    report = calc_metrics(y_true, y_pred)
    report["loss"] = total_loss / len(y_true)
    return report, y_true, y_pred


def calc_metrics(y_true, y_pred):
    """计算准确率、各类别指标和宏平均指标，分母为零时记为 0。"""
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("真实标签和预测标签必须非空且长度相同")

    # 混淆矩阵的行对应真实类别，列对应预测类别。
    num_classes = len(LABELS)
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for actual, pred in zip(y_true, y_pred):
        if not (0 <= actual < num_classes and 0 <= pred < num_classes):
            raise ValueError("标签越界")
        matrix[actual, pred] += 1

    # 逐类计算精确率、召回率和 F1。
    rows = []
    for i, name in enumerate(LABELS):
        tp = int(matrix[i, i])
        support = int(matrix[i, :].sum())  # 实际属于该类的样本数
        predicted_count = int(matrix[:, i].sum())  # 预测为该类的样本数

        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        rows.append(
            {
                "label": name,
                "chinese": LABELS_CHINESE[i],
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )

    # 宏平均给每个类别相同的权重。先算各类 F1，再取平均。
    correct = int(matrix.trace())  # 对角线之和即预测正确的样本数
    return {
        "accuracy": correct / len(y_true),
        "macro_precision": sum(row["precision"] for row in rows) / num_classes,
        "macro_recall": sum(row["recall"] for row in rows) / num_classes,
        "macro_f1": sum(row["f1"] for row in rows) / num_classes,
        "num_samples": len(y_true),
        "per_class": rows,
        "confusion_matrix": matrix.tolist(),
    }


def save_metrics(directory, report):
    """保存完整 JSON，并将两张表单独导出为可在 Excel 中打开的 CSV。"""
    directory = project_path(directory)

    # 保存完整评估报告
    save_json(directory / "metrics.json", report)

    # 导出逐类指标
    with (directory / "per_class.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(report["per_class"][0]))
        writer.writeheader()
        writer.writerows(report["per_class"])

    # 导出混淆矩阵
    with (directory / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["true/predicted"] + LABELS)
        for name, row in zip(LABELS, report["confusion_matrix"]):
            writer.writerow([name] + row)
