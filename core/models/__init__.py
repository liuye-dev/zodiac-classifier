"""根据实验配置构建十二分类网络。"""
from .resnet50 import build_resnet50
from .vgg16 import build_vgg16


def build_model(name, pretrained=False, dropout=0.5):
    if name == 'resnet50':
        return build_resnet50(pretrained)
    if name == 'vgg16':
        return build_vgg16(pretrained, dropout)
    raise ValueError(f'不支持的模型：{name}')
