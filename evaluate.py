"""在完整验证集或测试集上评估模型，导出分类指标和逐图预测。"""

import argparse
import csv
import hashlib

from core.common import LABELS, ROOT, project_path, save_json
from core.experiment import check_run


def main():
    """读取实验配置，确定评估结果的保存目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", help="另存到指定的新目录")
    args = parser.parse_args()

    run_dir = project_path(args.run_dir)
    cfg, weights = check_run(run_dir, task="evaluate")

    if args.output_dir:
        out = project_path(args.output_dir)
        if out.exists():
            parser.error("指定的输出目录已存在，请选择新目录")
    else:
        out = run_dir / f"evaluation-{args.split}"

    report = run_evaluation(cfg, weights, args.split, args.device, out)
    print(f"Accuracy={report['accuracy']:.4f}, macro-F1={report['macro_f1']:.4f}")
    print(f"结果已保存：{out}")


def run_evaluation(cfg, weights, split, device, out):
    """加载模型和数据，评估指定集合并导出结果。"""
    import paddle

    from core.dataset import build_loader
    from core.evaluating import evaluate, save_metrics
    from core.model import load_model

    paddle.set_device(device)
    loader = build_loader(cfg, split)
    model = load_model(
        cfg["model"],
        weights=weights,
        dropout=cfg.get("dropout_probability", 0.5),
    )

    report, truth, predicted = evaluate(model, loader)
    samples = loader.dataset.samples
    if not len(samples) == len(truth) == len(predicted):
        raise ValueError("图片、真实标签和预测结果的数量不一致")

    save_metadata(out, split, weights)
    save_metrics(out, report)
    save_predictions(out, samples, truth, predicted)
    return report


def save_metadata(out, split, weights):
    """记录评估所用的数据集划分和权重摘要。"""
    with weights.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()

    metadata = {
        "split": split,
        "checkpoint_sha256": checksum,
        "training_performed": False,
    }
    save_json(out / "input-preprocessing.json", metadata)


def save_predictions(out, samples, truth, predicted):
    """按验证集或测试集的原始顺序导出每张图片的真实类别和预测类别。"""
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "true_label", "predicted_label"])
        for (path, _), actual, pred in zip(samples, truth, predicted):
            image = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
            writer.writerow([image.as_posix(), LABELS[actual], LABELS[pred]])


if __name__ == "__main__":
    main()
