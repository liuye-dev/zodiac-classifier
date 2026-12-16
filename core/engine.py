"""训练期间的验证和训练后的测试共用同一套评估流程。"""

import paddle

from .metrics import classification_metrics


@paddle.no_grad()
def evaluate(model, loader):
    """返回整体指标，以及按加载顺序排列的真实标签和预测标签。"""
    # eval() 切换 Dropout 和 BatchNorm 的行为，no_grad() 关闭梯度记录。
    model.eval()
    truth = []
    predicted = []
    loss_sum = 0.0

    for images, labels in loader:
        logits = model(images)
        labels = labels.reshape([-1])
        loss = paddle.nn.functional.cross_entropy(logits, labels)

        # 交叉熵默认返回批次均值，先还原为该批的总损失。
        loss_sum += float(loss.item()) * images.shape[0]

        # softmax 不改变分数排序，直接取每张图分数最高的类别。
        truth.extend(labels.numpy().tolist())
        predicted.extend(logits.argmax(axis=1).numpy().tolist())

    # 汇总全部样本后再计算各类 F1，避免按批次平均造成偏差。
    report = classification_metrics(truth, predicted)
    report['loss'] = loss_sum / len(truth)
    return report, truth, predicted
