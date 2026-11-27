"""输入任意单张图片，输出前三个生肖候选和 softmax 分数。"""
import argparse
import json
from zodiac.common import project_path, read_config, LABELS, CHINESE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    import paddle
    from zodiac.data import build_transform, load_rgb
    from zodiac.models import build_model

    out = project_path(args.run_dir)
    cfg = read_config(out / 'config.json')
    paddle.set_device(args.device)
    model = build_model(cfg['model'])  # 加载本地权重，不下载 ImageNet 权重。
    model.set_state_dict(paddle.load(str(out / 'best.pdparams')))
    model.eval()
    image = build_transform(False, cfg['image_size'])(load_rgb(project_path(args.image))).unsqueeze(0)
    with paddle.no_grad():
        scores = paddle.nn.functional.softmax(model(image), axis=1).numpy()[0]
    candidates = sorted(range(12), key=lambda i: float(scores[i]), reverse=True)[:3]
    print(json.dumps([{'label': LABELS[i], 'chinese': CHINESE[i], 'score': float(scores[i])}
                      for i in candidates], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
