from paddle import nn
from paddle.vision.models import vgg16

from core.common import LABELS


def build_vgg16(pretrained=False, dropout=0.5):
    """先加载原网络权重，再替换生肖分类层。"""
    model = vgg16(pretrained=pretrained)
    model.classifier[6] = nn.Linear(4096, len(LABELS))
    for i, layer in enumerate(model.classifier):
        if isinstance(layer, nn.Dropout):
            model.classifier[i] = nn.Dropout(p=dropout)
    return model
