"""将 PaddlePaddle 的 ResNet50 适配到十二生肖分类任务。"""

from paddle import nn
from paddle.vision.models import resnet50

from core.common import LABELS


def build_resnet50(pretrained=False):
    """构建十二分类 ResNet50，可选用预训练权重。"""
    # 先按原网络结构加载可选的 ImageNet 权重，再替换最后的全连接层。
    model = resnet50(pretrained=pretrained)

    # 全局平均池化后每张图得到 2048 维特征，每个生肖对应一个输出分数。
    model.fc = nn.Linear(2048, len(LABELS))
    return model
