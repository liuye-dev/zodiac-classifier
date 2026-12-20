"""计算十二分类指标，导出逐类结果和混淆矩阵。"""

import csv
from pathlib import Path

from .common import LABELS_CHINESE, LABELS, save_json


def classification_metrics(truth, predicted):
    """根据类别编号计算准确率、各类指标和宏平均指标。零分母时记为 0。"""
    if not truth or len(truth) != len(predicted):
        raise ValueError("真实标签和预测标签必须非空且长度相同")

    # 行表示真实类别，列表示预测类别，对角线上的样本预测正确。
    num_classes = len(LABELS)
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for actual, pred in zip(truth, predicted):
        if not (0 <= actual < num_classes and 0 <= pred < num_classes):
            raise ValueError("标签越界")
        matrix[actual][pred] += 1

    rows = []
    for i, name in enumerate(LABELS):
        # 精确率的分母是预测为该类的数量，召回率的分母是该类真实样本数。
        true_positives = matrix[i][i]
        predicted_count = sum(row[i] for row in matrix)
        support = sum(matrix[i])

        precision = true_positives / predicted_count if predicted_count else 0.0
        recall = true_positives / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )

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
    correct = sum(matrix[i][i] for i in range(num_classes))
    return {
        "accuracy": correct / len(truth),
        "macro_precision": sum(row["precision"] for row in rows) / num_classes,
        "macro_recall": sum(row["recall"] for row in rows) / num_classes,
        "macro_f1": sum(row["f1"] for row in rows) / num_classes,
        "num_samples": len(truth),
        "per_class": rows,
        "confusion_matrix": matrix,
    }


def save_metrics(directory, report):
    """保存完整 JSON，并将两张表单独导出为可在 Excel 中打开的 CSV。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / "metrics.json", report)

    with (directory / "per_class.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(report["per_class"][0]))
        writer.writeheader()
        writer.writerows(report["per_class"])

    with (directory / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["true/predicted"] + LABELS)
        for name, row in zip(LABELS, report["confusion_matrix"]):
            writer.writerow([name] + row)
