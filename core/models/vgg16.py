"""将 PaddlePaddle 的 VGG16 适配到十二生肖分类任务。"""

from paddle import nn
from paddle.vision.models import vgg16

from core.common import LABELS


def build_vgg16(pretrained=False, dropout=0.5):
    """构建十二分类 VGG16，并设置分类器的 Dropout 概率。"""
    model = vgg16(pretrained=pretrained)

    # 保留前两个全连接层，将最后一层的 4096 维输入映射到 12 个类别。
    model.classifier[6] = nn.Linear(4096, len(LABELS))

    # 两处 Dropout 使用同一个丢弃概率，便于比较不同实验的正则化强度。
    for index, layer in enumerate(model.classifier):
        if isinstance(layer, nn.Dropout):
            model.classifier[index] = nn.Dropout(p=dropout)

    return model
