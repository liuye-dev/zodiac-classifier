"""微调十二生肖分类模型，按验证集准确率保存最佳权重。"""

import argparse
import csv
import random
import time

from core.common import LABELS, project_path, read_config, save_json


def build_optimizer(model, cfg):
    """对全部模型参数进行微调，每轮结束后更新一次学习率。"""
    import paddle

    schedule = paddle.optimizer.lr.CosineAnnealingDecay(
        learning_rate=cfg['learning_rate'],
        T_max=cfg['epochs'],
    )
    options = {
        'learning_rate': schedule,
        'parameters': model.parameters(),
        'weight_decay': cfg['weight_decay'],
    }

    # 配置校验只允许 Momentum 和 Adam，两者共用相同的学习率调度。
    if cfg['optimizer'] == 'momentum':
        optimizer = paddle.optimizer.Momentum(momentum=cfg['momentum'], **options)
    else:
        optimizer = paddle.optimizer.Adam(**options)

    return optimizer, schedule


def train_one_epoch(model, loader, optimizer, epoch, total_epochs):
    """完成一轮参数更新，返回按样本数加权的平均训练损失。"""
    import paddle

    # 上一轮验证调用了 eval()，这里恢复 Dropout 和 BatchNorm 的训练行为。
    model.train()
    loss_sum = 0.0
    sample_count = 0
    total_steps = len(loader)

    for step, (images, labels) in enumerate(loader, start=1):
        # 每张图输出 12 个原始分数。交叉熵内部会处理 softmax。
        logits = model(images)
        loss = paddle.nn.functional.cross_entropy(logits, labels.reshape([-1]))

        # 反向传播计算梯度，更新参数后清空梯度，避免累加到下一批。
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()

        # 最后一批可能不足 batch_size，按实际样本数累计损失。
        batch_size = images.shape[0]
        loss_sum += float(loss.item()) * batch_size
        sample_count += batch_size

        if step == 1 or step % 50 == 0 or step == total_steps:
            print(
                f'epoch {epoch}/{total_epochs} step {step}/{total_steps} '
                f'loss={loss_sum / sample_count:.4f}',
                flush=True,
            )

    return loss_sum / sample_count


def train(cfg):
    """准备一次独立实验，交替进行训练和验证，测试集留给最终评估。"""
    import numpy as np
    import paddle

    from core.dataset import ZodiacDataset
    from core.engine import evaluate
    from core.models import build_model
    from core.preprocessing import input_profile

    # 在创建数据加载器和初始化分类层之前固定随机种子。
    profile = input_profile(cfg)
    paddle.set_device(cfg['device'])
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    paddle.seed(cfg['seed'])

    # 每次实验使用独立目录，防止新配置与旧权重混用。
    out = project_path(cfg['output_dir'])
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'输出目录非空，请为本次实验配置新的 output_dir：{out}')
    out.mkdir(parents=True, exist_ok=True)

    run_config = {**cfg, 'input_profile': profile, 'paddle_version': paddle.__version__}
    save_json(out / 'config.json', run_config)
    save_json(out / 'labels.json', LABELS)

    # 两个集合共用读图方式，只有训练集启用随机增强和打乱顺序。
    root = project_path(cfg['data_dir'])
    train_data = ZodiacDataset(root, 'train', cfg['image_size'], profile)
    valid_data = ZodiacDataset(root, 'valid', cfg['image_size'], profile)
    loader_options = {
        'batch_size': cfg['batch_size'],
        'num_workers': cfg['num_workers'],
    }
    train_loader = paddle.io.DataLoader(train_data, shuffle=True, **loader_options)
    valid_loader = paddle.io.DataLoader(valid_data, shuffle=False, **loader_options)

    model = build_model(
        cfg['model'],
        pretrained=cfg['pretrained'],
        dropout=cfg.get('dropout_probability', 0.5),
    )
    (out / 'model.txt').write_text(str(model), encoding='utf-8')
    optimizer, schedule = build_optimizer(model, cfg)

    best_accuracy = -1.0
    total_epochs = cfg['epochs']
    start = time.perf_counter()

    fields = [
        'epoch', 'learning_rate', 'train_loss', 'val_loss', 'val_accuracy',
        'val_macro_f1', 'seconds', 'val_macro_precision', 'val_macro_recall',
        'validation_seconds',
    ]
    with (out / 'history.csv').open('w', newline='', encoding='utf-8') as history:
        writer = csv.DictWriter(history, fieldnames=fields)
        writer.writeheader()

        for epoch in range(1, total_epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, epoch, total_epochs)

            validation_start = time.perf_counter()
            report, _, _ = evaluate(model, valid_loader)
            validation_seconds = time.perf_counter() - validation_start

            # seconds 是从训练开始算起的累计时间，validation_seconds 只计本轮验证。
            row = {
                'epoch': epoch,
                'learning_rate': optimizer.get_lr(),
                'train_loss': train_loss,
                'val_loss': report['loss'],
                'val_accuracy': report['accuracy'],
                'val_macro_f1': report['macro_f1'],
                'seconds': time.perf_counter() - start,
                'val_macro_precision': report['macro_precision'],
                'val_macro_recall': report['macro_recall'],
                'validation_seconds': validation_seconds,
            }
            writer.writerow(row)
            history.flush()
            print(row, flush=True)

            # 准确率相同时保留先达到该成绩的轮次，确保权重与验证记录对应。
            if report['accuracy'] > best_accuracy:
                best_accuracy = report['accuracy']
                paddle.save(model.state_dict(), str(out / 'best.pdparams'))
                save_json(out / 'best-validation.json', {'epoch': epoch, **report})

            # 记录本轮实际学习率后，再推进到下一轮。
            schedule.step()

    print(f'训练完成，最优权重：{out / "best.pdparams"}')


def main():
    """读取并校验实验配置，启动模型训练。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/resnet50-baseline.json')
    args = parser.parse_args()

    train(read_config(args.config, task='train'))


if __name__ == '__main__':
    main()
