"""在完整验证集或测试集评价，导出分类指标和逐图预测。"""
import argparse
import csv
from zodiac.common import project_path, read_config, LABELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--split', choices=['valid', 'test'], default='test')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    import paddle
    from zodiac.data import ZodiacDataset
    from zodiac.models import build_model
    from zodiac.engine import evaluate
    from zodiac.metrics import save_metrics

    out = project_path(args.run_dir)
    cfg = read_config(out / 'config.json')
    paddle.set_device(args.device)
    dataset = ZodiacDataset(project_path(cfg['data_dir']), args.split, cfg['image_size'])
    loader = paddle.io.DataLoader(dataset, batch_size=cfg['batch_size'], num_workers=cfg['num_workers'])
    model = build_model(cfg['model'])
    model.set_state_dict(paddle.load(str(out / 'best.pdparams')))
    report, truth, predicted = evaluate(model, loader)
    destination = out / f'evaluation_{args.split}'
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
