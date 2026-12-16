"""输入单张图片，输出前三个生肖候选和 softmax 分数。"""
import argparse
import json
from functools import lru_cache
from io import BytesIO

import vgg_infer
from vgg_preprocessing import PROFILES, ALPHA_WHITE, LEGACY, load_rgb as vgg_rgb

from zodiac.common import CHINESE, LABELS, project_path, read_config, read_json


RESNET_FINAL = 'outputs/resnet50-02'
VGG_FINAL = 'outputs/vgg16-07/training-output'
DEFAULT_RUNS = {'resnet50': (RESNET_FINAL, None), 'vgg16': (VGG_FINAL, None)}


def check_run(run_dir, expected_model=None, profile=None):
    directory = project_path(run_dir)
    cfg = read_config(directory / 'config.json')
    if expected_model and cfg['model'] != expected_model:
        raise ValueError(f"所选目录需要 {expected_model}，实际配置为 {cfg['model']}：{directory}")
    labels = directory / 'labels.json'
    if labels.exists() and read_json(labels) != LABELS:
        raise ValueError(f'类别顺序与项目不一致，请核对 {labels}')
    # 07 的训练配置沿用原 RGB 读取，成员 4 的最终推理方案单独指定了白底。
    if profile is None and cfg.get('run_id') == 'vgg16-07' and cfg['model'] == 'vgg16':
        profile = ALPHA_WHITE
    profile = profile or cfg.get('input_profile', LEGACY)
    if profile not in PROFILES or (profile == 'alpha-white-v1' and cfg['model'] != 'vgg16'):
        raise ValueError(f"不支持的预处理组合：{cfg['model']} / {profile}")
    weights = directory / 'best.pdparams'
    if not weights.is_file() or not weights.stat().st_size:
        raise FileNotFoundError(f'缺少有效权重：{weights}，请放入与 config.json 同次训练的文件')
    return cfg, weights, profile


def read_image(path, profile):
    from PIL import Image
    from zodiac.data import load_rgb

    if isinstance(path, bytes):
        path = BytesIO(path)
        name = '上传图片'
    else:
        path = project_path(path)
        if not path.is_file():
            raise FileNotFoundError(f'找不到图片：{path}')
        name = path.name
    try:
        return load_rgb(path) if profile == LEGACY else vgg_rgb(path, profile=profile)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f'无法读取图片，请检查图片格式和完整性：{name}') from exc


def load_model(name, weights, dropout=0.5):
    import paddle
    from zodiac.models import build_model

    try:
        if name == 'vgg16':
            return vgg_infer.load_model(weights.parent, {'dropout_probability': dropout})
        model = build_model(name, pretrained=False)
        state = paddle.load(str(weights))
        missing, unexpected = model.set_state_dict(state)
    except Exception as exc:
        raise ValueError(f'权重读取失败，请核对 {name} 文件是否完整：{weights}') from exc
    if missing or unexpected:
        raise ValueError(f'权重与 {name} 网络结构不匹配，请核对实验目录：{weights}')
    model.eval()
    return model


@lru_cache(maxsize=2)
def cached_model(name, weights, dropout, device, version):
    """复用两种网络。设备或文件版本变化时重新加载。"""
    return load_model(name, weights, dropout)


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
    stat = weights.stat()
    version = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
    dropout = cfg.get('dropout_probability', 0.5)
    if type(dropout) not in (float, int) or not 0 <= dropout < 1:
        raise ValueError('dropout_probability 应在 [0, 1) 范围内')
    model = cached_model(cfg['model'], weights, dropout, device, version)
    with paddle.no_grad():
        scores = paddle.nn.functional.softmax(model(tensor), axis=1).numpy()[0]
    if len(scores) != len(LABELS) or not all(0 <= s <= 1 for s in scores):
        raise ValueError('模型输出异常，请检查权重和输入图片')
    top = sorted(range(len(LABELS)), key=lambda i: float(scores[i]), reverse=True)[:3]
    return [dict(label=LABELS[i], chinese=CHINESE[i], score=float(scores[i])) for i in top]


def predict_both(image, runs=DEFAULT_RUNS, device='cpu'):
    """同一原图分别按两个实验的设置预测，单个模型失败时保留另一组结果。"""
    results = {}
    for name, (directory, profile) in runs.items():
        try:
            scores = predict(directory, image, device=device, profile=profile, expected_model=name)
            results[name] = {'candidates': scores}
        except (OSError, ValueError, RuntimeError) as exc:
            results[name] = {'error': str(exc)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--both', action='store_true', help='同时使用 ResNet50-02 和 VGG16-07')
    mode.add_argument('--run-dir', help='含 config.json 和 best.pdparams 的实验目录')
    parser.add_argument('--image', required=True, help='待预测图片路径')
    parser.add_argument('--device', default='cpu', help='默认 cpu，可指定 gpu:0')
    parser.add_argument('--input-profile', choices=PROFILES, help='覆盖实验配置中的图片读取方式')
    args = parser.parse_args()
    if args.both:
        if args.input_profile:
            parser.error('--both 使用各模型的默认预处理，请勿指定 --input-profile')
        result = predict_both(args.image, device=args.device)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if any('error' in item for item in result.values()):
            raise SystemExit(1)
        return
    try:
        result = predict(args.run_dir, args.image, args.device, args.input_profile)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
