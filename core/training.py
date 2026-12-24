"""训练阶段的优化器、学习率调度和单轮参数更新"""

import paddle
import paddle.nn.functional as F


def build_optimizer(model, cfg):
    """构建优化器和余弦退火学习率调度器"""

    scheduler = paddle.optimizer.lr.CosineAnnealingDecay(
        learning_rate=cfg["learning_rate"],
        T_max=cfg["epochs"],
    )
    options = {
        "learning_rate": scheduler,
        "parameters": model.parameters(),
        "weight_decay": cfg["weight_decay"],
    }

    # 配置校验只允许 Momentum 和 Adam，两者共用相同的学习率调度
    if cfg["optimizer"] == "momentum":
        optimizer = paddle.optimizer.Momentum(momentum=cfg["momentum"], **options)
    else:
        optimizer = paddle.optimizer.Adam(**options)

    return optimizer, scheduler


def train_one_epoch(model, loader, optimizer):
    """完成一轮参数更新，返回按样本数加权的平均训练损失"""

    # 上一轮验证调用了 eval()，这里恢复 Dropout 和 BatchNorm 的训练行为
    model.train()
    total_loss = 0.0
    num_samples = 0
    total_steps = len(loader)

    # loader 每次提供一批图片及对应的真实标签
    for step, (images, labels) in enumerate(loader, start=1):
        # 每张图输出 12 个原始分数，交叉熵内部会处理 Softmax
        logits = model(images)
        # 对单张图片，Loss = -ln(P)，P 为输出的真实类别概率
        loss = F.cross_entropy(logits, labels.reshape([-1]))

        # 反向传播计算梯度，更新参数后清空梯度，避免累加到下一批
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()

        # 最后一批可能不足 batch_size，按实际样本数累计损失
        batch_size = images.shape[0]
        total_loss += loss.item() * batch_size
        num_samples += batch_size

        if step == 1 or step % 50 == 0 or step == total_steps:
            avg_loss = total_loss / num_samples
            print(f"  step {step}/{total_steps} loss={avg_loss:.4f}", flush=True)

    return total_loss / num_samples
