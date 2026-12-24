"""微调十二生肖分类模型，按验证集准确率保存最佳权重"""

import argparse
import csv
from time import perf_counter

from core.common import save_json
from core.experiment import prepare_experiment, read_config


def main():
    """读取并校验实验配置，启动模型训练"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/resnet50-baseline.json")
    args = parser.parse_args()

    cfg = read_config(args.config, task="train")
    train(cfg)


def train(cfg):
    """每轮训练后运行验证，按验证准确率保存最佳权重"""
    from core.dataset import build_loader
    from core.model import load_model
    from core.training import build_optimizer, train_one_epoch

    out = prepare_experiment(cfg)  # 输出目录
    # 数据集加载器
    train_loader = build_loader(cfg, "train")
    valid_loader = build_loader(cfg, "valid")

    # 模型
    model = load_model(
        cfg["model"],
        pretrained=cfg["pretrained"],
        dropout=cfg.get("dropout_probability", 0.5),
    )
    (out / "model.txt").write_text(str(model), encoding="utf-8")

    # 优化器，学习率调度器（余弦退火）
    optimizer, scheduler = build_optimizer(model, cfg)

    total_epochs = cfg["epochs"]

    # 选择最优模型权重时，以验证集准确率（Accuracy）作为依据
    # Accuracy 可以反映总共有多少图片分类正确，TP（真正例） + TN（真负例） / P + N
    # 因为类别分布均匀、各类别分类同等重要
    # 准确率持平时，保留先达到该成绩的权重
    best_accuracy = -1.0

    start = perf_counter()  # 记录时间

    with (out / "history.csv").open("w", newline="", encoding="utf-8") as history:
        for epoch in range(1, total_epochs + 1):
            print(f"epoch {epoch}/{total_epochs}", flush=True)
            train_loss = train_one_epoch(model, train_loader, optimizer)
            report, validation_seconds = validate(model, valid_loader)

            record_epoch(
                history,
                epoch,
                train_loss,
                report,
                learning_rate=optimizer.get_lr(),
                seconds=perf_counter() - start,
                validation_seconds=validation_seconds,
            )

            # 准确率持平时，保留先达到该成绩的权重
            if report["accuracy"] > best_accuracy:
                save_best(out, model, epoch, report)
                best_accuracy = report["accuracy"]

            # 记录完本轮学习率，再更新下一轮的学习率
            scheduler.step()

    print(f"训练完成，最优权重：{out / 'best.pdparams'}")


def validate(model, loader):
    """只取训练需要的验证指标，并统计本轮验证耗时"""
    from core.evaluating import evaluate

    start = perf_counter()
    report, _, _ = evaluate(model, loader)
    return report, perf_counter() - start


def save_best(out, model, epoch, report):
    """保存同一轮的模型权重和完整验证结果"""
    import paddle

    weights = model.state_dict()
    path = out / "best.pdparams"

    paddle.save(weights, str(path))

    # ** 可以将字典解包
    save_json(out / "best-validation.json", {"epoch": epoch, **report})


def record_epoch(
    history, epoch, train_loss, report, *, learning_rate, seconds, validation_seconds
):
    """记录本轮指标，seconds 是累计耗时，validation_seconds 是本轮验证耗时"""
    row = {
        "epoch": epoch,
        "learning_rate": learning_rate,
        "train_loss": train_loss,
        "val_loss": report["loss"],
        "val_accuracy": report["accuracy"],
        "val_macro_f1": report["macro_f1"],
        "seconds": seconds,
        "val_macro_precision": report["macro_precision"],
        "val_macro_recall": report["macro_recall"],
        "validation_seconds": validation_seconds,
    }
    writer = csv.writer(history)
    if epoch == 1:
        writer.writerow(row.keys())
    writer.writerow(row.values())
    history.flush()
    print(row, flush=True)


if __name__ == "__main__":
    main()
