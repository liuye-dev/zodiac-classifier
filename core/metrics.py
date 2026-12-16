"""行是真实类别，列是预测类别；零分母时指标定义为 0。"""
import csv
from pathlib import Path

from core.common import LABELS, CHINESE, save_json


def classification_metrics(truth, predicted):
    if not truth or len(truth) != len(predicted):
        raise ValueError('真实标签和预测标签必须非空且长度相同')
    n = len(LABELS)
    matrix = [[0] * n for _ in range(n)]
    for actual, pred in zip(truth, predicted):
        if not (0 <= actual < n and 0 <= pred < n):
            raise ValueError('标签越界')
        matrix[actual][pred] += 1
    rows = []
    for i, name in enumerate(LABELS):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted_count = sum(row[i] for row in matrix)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(dict(label=name, chinese=CHINESE[i], precision=precision,
                         recall=recall, f1=f1, support=support))
    return dict(accuracy=sum(matrix[i][i] for i in range(n)) / len(truth),
                macro_precision=sum(r['precision'] for r in rows) / n,
                macro_recall=sum(r['recall'] for r in rows) / n,
                macro_f1=sum(r['f1'] for r in rows) / n,
                num_samples=len(truth), per_class=rows, confusion_matrix=matrix)


def save_metrics(directory, report):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / 'metrics.json', report)
    with (directory / 'per_class.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(report['per_class'][0]))
        writer.writeheader()
        writer.writerows(report['per_class'])
    with (directory / 'confusion_matrix.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['true/predicted'] + LABELS)
        for name, row in zip(LABELS, report['confusion_matrix']):
            writer.writerow([name] + row)
