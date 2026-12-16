"""训练经典 CNN，仅用验证集选择最优模型。"""
import argparse
import csv
import random
import time

from core.common import LABELS, project_path, read_config, save_json


def train(cfg):
    import numpy as np
    import paddle
    from core.dataset import ZodiacDataset
    from core.preprocessing import input_profile
    from core.models import build_model
    from core.engine import evaluate

    profile = input_profile(cfg)
    paddle.set_device(cfg['device'])
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    paddle.seed(cfg['seed'])
    out = project_path(cfg['output_dir'])
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'输出目录非空，请为本次实验配置新的 output_dir：{out}')
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / 'config.json', {**cfg, 'input_profile': profile, 'paddle_version': paddle.__version__})
    save_json(out / 'labels.json', LABELS)
    root = project_path(cfg['data_dir'])
    train_data = ZodiacDataset(root, 'train', cfg['image_size'], profile)
    valid_data = ZodiacDataset(root, 'valid', cfg['image_size'], profile)
    train_loader = paddle.io.DataLoader(train_data, batch_size=cfg['batch_size'],
                                        shuffle=True, num_workers=cfg['num_workers'])
    valid_loader = paddle.io.DataLoader(valid_data, batch_size=cfg['batch_size'],
                                        num_workers=cfg['num_workers'])
    model = build_model(cfg['model'], cfg['pretrained'], cfg.get('dropout_probability', 0.5))
    (out / 'model.txt').write_text(str(model), encoding='utf-8')
    schedule = paddle.optimizer.lr.CosineAnnealingDecay(
        learning_rate=cfg['learning_rate'], T_max=cfg['epochs'])
    kwargs = dict(learning_rate=schedule, parameters=model.parameters(),
                  weight_decay=cfg['weight_decay'])
    if cfg['optimizer'] == 'momentum':
        optimizer = paddle.optimizer.Momentum(momentum=cfg['momentum'], **kwargs)
    else:
        optimizer = paddle.optimizer.Adam(**kwargs)
    best = -1.0
    start = time.perf_counter()
    with (out / 'history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'learning_rate', 'train_loss',
            'val_loss', 'val_accuracy', 'val_macro_f1', 'seconds',
            'val_macro_precision', 'val_macro_recall', 'validation_seconds'])
        writer.writeheader()
        for epoch in range(1, cfg['epochs'] + 1):
            model.train()
            train_loss, count = 0.0, 0
            for step, (images, labels) in enumerate(train_loader, start=1):
                logits = model(images)
                loss = paddle.nn.functional.cross_entropy(logits, labels.reshape([-1]))
                loss.backward()
                optimizer.step()
                optimizer.clear_grad()
                train_loss += float(loss.item()) * images.shape[0]
                count += images.shape[0]
                if step == 1 or step % 50 == 0 or step == len(train_loader):
                    print(f"epoch {epoch}/{cfg['epochs']} step {step}/{len(train_loader)} "
                          f"loss={train_loss / count:.4f}", flush=True)
            validation_start = time.perf_counter()
            report, _, _ = evaluate(model, valid_loader)
            validation_seconds = time.perf_counter() - validation_start
            row = dict(epoch=epoch, learning_rate=optimizer.get_lr(), train_loss=train_loss / count,
                       val_loss=report['loss'], val_accuracy=report['accuracy'],
                       val_macro_precision=report['macro_precision'], val_macro_recall=report['macro_recall'],
                       validation_seconds=validation_seconds, val_macro_f1=report['macro_f1'],
                       seconds=time.perf_counter() - start)
            writer.writerow(row)
            f.flush()
            print(row, flush=True)
            if report['accuracy'] > best:
                best = report['accuracy']
                paddle.save(model.state_dict(), str(out / 'best.pdparams'))
                save_json(out / 'best-validation.json', {'epoch': epoch, **report})
            schedule.step()
    print(f'训练完成，最优权重：{out / "best.pdparams"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/resnet50-baseline.json')
    args = parser.parse_args()
    train(read_config(args.config, task='train'))


if __name__ == '__main__':
    main()
