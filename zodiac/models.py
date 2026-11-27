import paddle
from paddle import nn


def build_model(name, pretrained=False):
    if name not in ('resnet18', 'resnet50', 'vgg16'):
        raise ValueError(f'不支持的模型：{name}')
    # 先加载完整 ImageNet 权重，再替换分类层，避免预训练权重维度不匹配。
    model = getattr(paddle.vision.models, name)(pretrained=pretrained)
    if name.startswith('resnet'):
        model.fc = nn.Linear(512 if name == 'resnet18' else 2048, 12)
    else:
        model.classifier[6] = nn.Linear(4096, 12)
    return model
