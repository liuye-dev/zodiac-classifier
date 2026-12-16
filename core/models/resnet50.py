from paddle import nn
from paddle.vision.models import resnet50

from core.common import LABELS


def build_resnet50(pretrained=False):
    """先加载原网络权重，再替换生肖分类层。"""
    model = resnet50(pretrained=pretrained)
    model.fc = nn.Linear(2048, len(LABELS))
    return model
