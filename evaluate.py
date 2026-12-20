"""在完整验证集或测试集上评估模型，导出分类指标和逐图预测。"""

import argparse
import csv
import hashlib

from core.common import LABELS, project_path, save_json
from core.predictor import check_run, load_model
from core.preprocessing import PROFILES, input_profile


def main():
    """在验证集或测试集上评估模型，导出分类指标和逐图预测。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--split', choices=['valid', 'test'], default='test')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--input-profile', choices=PROFILES, help='覆盖默认推理预处理')
    parser.add_argument('--output-dir', help='另存到指定的新目录')
    args = parser.parse_args()

    import paddle

    from core.dataset import ZodiacDataset
    from core.engine import evaluate
    from core.metrics import save_metrics

    run_dir = project_path(args.run_dir)
    cfg, weights, profile = check_run(run_dir, task='evaluate', profile=args.input_profile)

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
        profile=profile,
    )
    loader = paddle.io.DataLoader(
        dataset,
        batch_size=cfg['batch_size'],
        shuffle=False,
        num_workers=cfg['num_workers'],
    )

    model = load_model(cfg['model'], weights, cfg.get('dropout_probability', 0.5))
    report, truth, predicted = evaluate(model, loader)

    # 对照白底和旧版 RGB 读取方式时，用权重摘要确认两次评估使用同一份模型。
    with weights.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()

    training_profile = input_profile(cfg)
    metadata = {
        'training_input_profile': training_profile,
        'input_profile': profile,
        'split': args.split,
        'checkpoint_sha256': checksum,
        'preprocessing_diagnostic': profile != training_profile,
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
