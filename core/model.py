"""构建分类网络，统一加载预训练权重或本地权重。"""

import paddle
from paddle import nn
from paddle.vision.models import resnet50, vgg16

from .common import LABELS


def design_model(name, pretrained=False, dropout=0.5):
    """按需设计网络。"""
    if name == "resnet50":
        model = resnet50(pretrained=pretrained)
        model.fc = nn.Linear(2048, len(LABELS))

    elif name == "vgg16":
        model = vgg16(pretrained=pretrained)
        model.classifier[6] = nn.Linear(4096, len(LABELS))

        # VGG16 分类器中的两处 Dropout 使用相同的丢弃概率。
        for index, layer in enumerate(model.classifier):
            if isinstance(layer, nn.Dropout):
                model.classifier[index] = nn.Dropout(p=dropout)

    else:
        raise ValueError(f"不支持的模型：{name}")

    return model


def load_model(name, *, pretrained=False, weights=None, dropout=0.5):
    """创建独立模型，支持随机初始化、ImageNet 预训练或本地权重。"""
    if pretrained and weights is not None:
        raise ValueError("不能同时使用 ImageNet 预训练权重和本地权重")

    model = design_model(name, pretrained=pretrained, dropout=dropout)
    if weights is None:
        return model

    # 本地权重包含十二分类层，必须在替换分类层后加载。
    try:
        state = paddle.load(str(weights))
        missing, unexpected = model.set_state_dict(state)
    except Exception as exc:
        raise ValueError(f"权重读取失败，请核对 {name} 文件：{weights}") from exc

    if missing or unexpected:
        raise ValueError(f"权重与 {name} 网络结构不匹配，请核对实验目录：{weights}")

    return model
