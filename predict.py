"""输入单张图片，输出前三个生肖候选和 softmax 分数。"""
import argparse
import json

from zodiac.common import CHINESE, LABELS, project_path, read_config, read_json

PROFILES = ('legacy-rgb-v1', 'alpha-white-v1')


def check_run(run_dir, expected_model=None, profile=None):
    directory = project_path(run_dir)
    cfg = read_config(directory / 'config.json')
    if expected_model and cfg['model'] != expected_model:
        raise ValueError(f"所选目录需要 {expected_model}，实际配置为 {cfg['model']}：{directory}")
    labels = directory / 'labels.json'
    if labels.exists() and read_json(labels) != LABELS:
        raise ValueError(f'类别顺序与项目不一致，请核对 {labels}')
    profile = profile or cfg.get('input_profile', PROFILES[0])
    if profile not in PROFILES or (profile == 'alpha-white-v1' and cfg['model'] != 'vgg16'):
        raise ValueError(f"不支持的预处理组合：{cfg['model']} / {profile}")
    weights = directory / 'best.pdparams'
    if not weights.is_file() or not weights.stat().st_size:
        raise FileNotFoundError(f'缺少有效权重：{weights}，请放入与 config.json 同次训练的文件')
    return cfg, weights, profile


def read_image(path, profile):
    from PIL import Image, ImageOps
    from zodiac.data import load_rgb

    path = project_path(path)
    if not path.is_file():
        raise FileNotFoundError(f'找不到图片：{path}')
    try:
        if profile == 'legacy-rgb-v1':
            return load_rgb(path)
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source)
            if 'A' in image.getbands() or 'transparency' in image.info:
                rgba = image.convert('RGBA')
                white = Image.new('RGBA', image.size, 'white')
                return Image.alpha_composite(white, rgba).convert('RGB')
            return image.convert('RGB')
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f'无法读取图片，请检查图片格式和完整性：{path.name}') from exc


def load_model(name, weights):
    import paddle
    from zodiac.models import build_model

    model = build_model(name, pretrained=False)
    try:
        state = paddle.load(str(weights))
        missing, unexpected = model.set_state_dict(state)
    except Exception as exc:
        raise ValueError(f'权重读取失败，请核对 {name} 文件是否完整：{weights}') from exc
    if missing or unexpected:
        raise ValueError(f'权重与 {name} 网络结构不匹配，请核对实验目录：{weights}')
    model.eval()
    return model


def predict(run_dir, image, device='cpu', profile=None, expected_model=None):
    cfg, weights, profile = check_run(run_dir, expected_model, profile)
    import paddle
    from zodiac.data import build_transform

    try:
        paddle.set_device(device)
    except (ValueError, RuntimeError, AssertionError) as exc:
        raise ValueError(f'无法使用设备 {device}，请尝试 --device cpu') from exc
    rgb = read_image(image, profile)
    tensor = build_transform(False, cfg['image_size'])(rgb).unsqueeze(0)
    model = load_model(cfg['model'], weights)
    with paddle.no_grad():
        scores = paddle.nn.functional.softmax(model(tensor), axis=1).numpy()[0]
    if len(scores) != len(LABELS) or not all(0 <= s <= 1 for s in scores):
        raise ValueError('模型输出异常，请检查权重和输入图片')
    top = sorted(range(len(LABELS)), key=lambda i: float(scores[i]), reverse=True)[:3]
    return [dict(label=LABELS[i], chinese=CHINESE[i], score=float(scores[i])) for i in top]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, help='含 config.json 和 best.pdparams 的实验目录')
    parser.add_argument('--image', required=True, help='待预测图片路径')
    parser.add_argument('--device', default='cpu', help='默认 cpu，可指定 gpu:0')
    parser.add_argument('--input-profile', choices=PROFILES, help='覆盖实验配置中的图片读取方式')
    args = parser.parse_args()
    try:
        result = predict(args.run_dir, args.image, args.device, args.input_profile)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
