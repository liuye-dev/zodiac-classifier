"""在完整验证集或测试集评价，导出分类指标和逐图预测。"""
import argparse
import csv
import hashlib
from core.common import LABELS, project_path, save_json
from core.preprocessing import PROFILES, input_profile
from core.predictor import check_run, load_model


def main():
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

    out = project_path(args.run_dir)
    cfg, weights, profile = check_run(out, task='evaluate', profile=args.input_profile)
    destination = project_path(args.output_dir) if args.output_dir else out / f'evaluation-{args.split}'
    if args.output_dir and destination.exists():
        parser.error('指定的输出目录已存在，请选择新目录')
    paddle.set_device(args.device)
    dataset = ZodiacDataset(project_path(cfg['data_dir']), args.split, cfg['image_size'], profile)
    loader = paddle.io.DataLoader(dataset, batch_size=cfg['batch_size'], num_workers=cfg['num_workers'])
    model = load_model(cfg['model'], weights, cfg.get('dropout_probability', 0.5))
    report, truth, predicted = evaluate(model, loader)
    with weights.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    training_profile = input_profile(cfg)
    save_json(destination / 'input-preprocessing.json', {
        'training_input_profile': training_profile, 'input_profile': profile,
        'split': args.split, 'checkpoint_sha256': checksum,
        'preprocessing_diagnostic': profile != training_profile, 'training_performed': False,
    })
    save_metrics(destination, report)
    with (destination / 'predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'true_label', 'predicted_label'])
        writer.writerows((str(sample[0]), LABELS[t], LABELS[p])
                         for sample, t, p in zip(dataset.samples, truth, predicted))
    print(f'Accuracy={report["accuracy"]:.4f}, macro-F1={report["macro_f1"]:.4f}')
    print(f'结果已保存：{destination}')


if __name__ == '__main__':
    main()
