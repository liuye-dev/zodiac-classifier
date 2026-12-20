"""单张图片推理，输出前三个生肖候选和 Softmax 分数。"""

from functools import lru_cache

from .common import LABELS, LABELS_CHINESE, check_run
from .preprocessing import build_transform, load_rgb

DEFAULT_RUNS = {
    "resnet50": "outputs/resnet50-02",
    "vgg16": "outputs/vgg16-07",
}


def prepare_input(image, image_size):
    """将单张图片转换为形状为 [1, 3, H, W] 的输入张量。"""
    image_rgb = load_rgb(image)
    transform = build_transform(training=False, image_size=image_size)
    image_tensor = transform(image_rgb).unsqueeze(
        0
    )  # [3, 224, 224] -> [1, 3, 224, 224]
    return image_tensor


def inference(model, image_tensor):
    """执行前向传播，按 Softmax 分数降序返回前三个生肖。"""
    import paddle

    # 关闭梯度计算，因为 Forward 不需要，节约资源。
    with paddle.no_grad():
        logits = model(image_tensor)  # Tensor[1, 12]
        # Tensor[1, 12] -> NDArray [1, 12] -> NDArray [12]
        scores = paddle.nn.functional.softmax(logits, axis=1).numpy()[0]

    if len(scores) != len(LABELS) or not all(0 <= s <= 1 for s in scores):
        raise ValueError("模型输出异常，请检查权重和输入图片")

    top_3 = sorted(range(len(LABELS)), key=lambda i: float(scores[i]), reverse=True)[:3]
    return [
        {"label": LABELS[i], "chinese": LABELS_CHINESE[i], "score": float(scores[i])}
        for i in top_3
    ]


def predict_both(image, runs=DEFAULT_RUNS, device="cpu"):
    """两个模型共用同一份输入，分别返回预测结果或错误。"""
    import paddle

    results = {}
    image_tensor = None
    for name, directory in runs.items():
        try:
            cfg, weights = check_run(directory, expected_model=name)
            if image_tensor is None:
                paddle.set_device(device)
                image_tensor = prepare_input(image, cfg["image_size"])

            model = load_cached_model(
                name, weights, cfg.get("dropout_probability", 0.5), device
            )
            results[name] = {"candidates": inference(model, image_tensor)}
        except (OSError, ValueError, RuntimeError, AssertionError) as exc:
            results[name] = {"error": str(exc)}

    return results


# LRU 缓存机制，将两个加载好的模型保存在内存中，避免每次预测时重复加载权重，提高预测速度。
@lru_cache(maxsize=2)
def load_cached_model(name, weights, dropout, device):
    """缓存网页推理模型，加快推理速度。"""
    from .models import load_model

    # 调用方已设置设备，device 参与缓存键，避免跨设备复用模型。
    model = load_model(name, weights=weights, dropout=dropout)
    model.eval()  # 评估模式，用于验证、测试和推理，关闭 Dropout，BN 使用训练期间积累的统计量。
    return model
