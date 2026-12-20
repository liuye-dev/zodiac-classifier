"""输入单张图片，输出前三个生肖候选和 softmax 分数。"""

from functools import lru_cache
from io import BytesIO

from .common import LABELS_CHINESE, LABELS, project_path, read_config, read_json
from .preprocessing import build_transform, input_profile, load_rgb

DEFAULT_RUNS = {
    "resnet50": "outputs/resnet50-02",
    "vgg16": "outputs/vgg16-07",
}


def check_run(run_dir, *, task="predict", expected_model=None, profile=None):
    """校验模型类型、类别顺序和权重路径，并确定本次读图方式。"""
    directory = project_path(run_dir)
    cfg = read_config(directory / "config.json", task=task)
    if expected_model and cfg["model"] != expected_model:
        raise ValueError(
            f"所选目录需要 {expected_model}，实际配置为 {cfg['model']}：{directory}"
        )

    # 相同维度的分类层也可能使用不同的类别顺序。
    labels = directory / "labels.json"
    if labels.exists() and read_json(labels) != LABELS:
        raise ValueError(f"类别顺序与项目不一致，请核对 {labels}")

    profile = input_profile(cfg, inference=True, override=profile)

    # 旧版本单独保存训练预处理信息。
    metadata = directory / "input-preprocessing.json"
    if metadata.exists() and read_json(metadata).get("profile") != input_profile(cfg):
        raise ValueError("训练预处理记录与配置不一致")

    weights = directory / "best.pdparams"
    if not weights.is_file() or not weights.stat().st_size:
        raise FileNotFoundError(
            f"缺少有效权重：{weights}，请放入与 config.json 同次训练的文件"
        )
    return cfg, weights, profile


def read_image(path, profile):
    """从文件或上传数据读取图片，按指定方案转换为 RGB。"""
    from PIL import Image

    if isinstance(path, bytes):
        path = BytesIO(path)
        name = "上传图片"
    else:
        path = project_path(path)
        if not path.is_file():
            raise FileNotFoundError(f"找不到图片：{path}")
        name = path.name

    try:
        return load_rgb(path, profile)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"无法读取图片，请检查图片格式和完整性：{name}") from exc


def load_model(name, weights, dropout=0.5):
    """构建网络，加载并核对本地权重，切换到评估模式。"""
    import paddle

    from .models import build_model

    try:
        # 本地权重包含整个网络，推理时无需下载 ImageNet 权重。
        model = build_model(name, pretrained=False, dropout=dropout)
        state = paddle.load(str(weights))
        missing, unexpected = model.set_state_dict(state)
    except Exception as exc:
        raise ValueError(
            f"权重读取失败，请核对 {name} 文件是否完整：{weights}"
        ) from exc

    if missing or unexpected:
        raise ValueError(f"权重与 {name} 网络结构不匹配，请核对实验目录：{weights}")

    model.eval()
    return model


@lru_cache(maxsize=2)
def cached_model(name, weights, dropout, device):
    """按设备分别缓存模型。替换同路径权重后需重启演示服务。"""
    return load_model(name, weights, dropout)


def prepare_input(image, profile, device, image_size):
    """设置推理设备，将单张图片转换为带批次维度的输入张量。"""
    import paddle

    try:
        paddle.set_device(device)
    except (ValueError, RuntimeError, AssertionError) as exc:
        raise ValueError(f"无法使用设备 {device}，请尝试 --device cpu") from exc

    rgb = read_image(image, profile)
    transform = build_transform(training=False, image_size=image_size)

    # 补上批次维度，将单张图片从 [3, H, W] 转成 [1, 3, H, W]。
    return transform(rgb).unsqueeze(0)


def top_three(cfg, weights, tensor, device):
    """执行推理，按分数降序返回前三个生肖及其分数。"""
    import paddle

    model = cached_model(
        cfg["model"], weights, cfg.get("dropout_probability", 0.5), device
    )
    with paddle.no_grad():
        logits = model(tensor)
        scores = paddle.nn.functional.softmax(logits, axis=1).numpy()[0]

    if len(scores) != len(LABELS) or not all(0 <= s <= 1 for s in scores):
        raise ValueError("模型输出异常，请检查权重和输入图片")

    top = sorted(range(len(LABELS)), key=lambda i: float(scores[i]), reverse=True)[:3]
    return [
        {"label": LABELS[i], "chinese": LABELS_CHINESE[i], "score": float(scores[i])}
        for i in top
    ]


def predict(run_dir, image, device="cpu", profile=None):
    """使用指定实验的配置和权重预测单张图片。"""
    cfg, weights, profile = check_run(run_dir, profile=profile)
    tensor = prepare_input(image, profile, device, cfg["image_size"])
    return top_three(cfg, weights, tensor, device)


def predict_both(image, runs=DEFAULT_RUNS, device="cpu", profile=None):
    """两种模型共用同一份 224×224 输入，分别返回预测或错误。"""
    results = {}
    tensor = None

    for name, directory in runs.items():
        try:
            cfg, weights, mode = check_run(
                directory, expected_model=name, profile=profile
            )

            # 首个可用模型负责准备输入，另一个模型直接复用张量。
            if tensor is None:
                tensor = prepare_input(image, mode, device, cfg["image_size"])
            results[name] = {"candidates": top_three(cfg, weights, tensor, device)}
        except (OSError, ValueError, RuntimeError) as exc:
            results[name] = {"error": str(exc)}

    return results
