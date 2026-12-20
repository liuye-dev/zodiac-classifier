"""在完整验证集或测试集上评估模型，导出分类指标和逐图预测。"""

import argparse
import csv
import hashlib

from core.common import LABELS, check_run, project_path, save_json


def main():
    """在验证集或测试集上评估模型，导出分类指标和逐图预测。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--split', choices=['valid', 'test'], default='test')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output-dir', help='另存到指定的新目录')
    args = parser.parse_args()

    import paddle

    from core.dataset import ZodiacDataset
    from core.evaluation import evaluate, save_metrics
    from core.models import load_model

    run_dir = project_path(args.run_dir)
    cfg, weights = check_run(run_dir, task='evaluate')

    destination = run_dir / f'evaluation-{args.split}'
    if args.output_dir:
        destination = project_path(args.output_dir)
        if destination.exists():
            parser.error('指定的输出目录已存在，请选择新目录')

    # 保持数据集顺序，确保导出时每张图片与它的预测结果一一对应。
    paddle.set_device(args.device)
    dataset = ZodiacDataset(
        project_path(cfg['data_dir']),
        args.split,
        image_size=cfg['image_size'],
    )
    loader = paddle.io.DataLoader(
        dataset,
        batch_size=cfg['batch_size'],
        shuffle=False,
        num_workers=cfg['num_workers'],
    )

    model = load_model(
        cfg['model'],
        weights=weights,
        dropout=cfg.get('dropout_probability', 0.5),
    )
    report, truth, predicted = evaluate(model, loader)

    # 记录权重摘要，便于复核评估使用的模型。
    with weights.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()

    metadata = {
        'split': args.split,
        'checkpoint_sha256': checksum,
        'training_performed': False,
    }
    save_json(destination / 'input-preprocessing.json', metadata)
    save_metrics(destination, report)

    with (destination / 'predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'true_label', 'predicted_label'])
        for (path, _), actual, pred in zip(dataset.samples, truth, predicted):
            writer.writerow([str(path), LABELS[actual], LABELS[pred]])

    print(f'Accuracy={report["accuracy"]:.4f}, macro-F1={report["macro_f1"]:.4f}')
    print(f'结果已保存：{destination}')


if __name__ == '__main__':
    main()
