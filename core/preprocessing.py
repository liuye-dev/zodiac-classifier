"""读取图片并构建训练、评估与预测共用的图像变换。"""

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

from .common import project_path


def load_rgb(path):
    """读取本地文件或上传数据，按 EXIF 校正方向并转换为 RGB。"""
    if isinstance(path, bytes):
        path = BytesIO(path)
        name = "上传图片"
    elif isinstance(path, (str, Path)):
        path = project_path(path)
        name = path.name
    else:
        name = "图片流"

    try:
        with Image.open(path) as source:
            return ImageOps.exif_transpose(source).convert("RGB")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"找不到图片：{path}") from exc
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"无法读取图片，请检查图片格式和完整性：{name}") from exc


def build_transform(training=False, image_size=224):
    """生成训练或评估所需的变换，输出形状为 [C, H, W]。"""
    from paddle.vision import transforms as T

    if training:
        # 训练时随机改变主体的大小、位置和颜色，增加训练样本的多样性。
        steps = [
            T.RandomResizedCrop(image_size),  # 随机裁剪并缩放。
            T.RandomHorizontalFlip(0.5),  # 随机水平翻转，0.5 概率。
            T.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
            ),  # 随机颜色扰动，分别是亮度、对比度、饱和度、色调，增强模型对光照、色彩和拍摄环境变化的适应能力。
        ]
    else:
        # 验证、测试和预测使用同一套固定裁剪，便于比较不同模型。
        steps = [
            T.Resize(256),  # 短边缩放至 256 像素，高宽比不变。
            T.CenterCrop(image_size),  # 中心剪裁为 224。
        ]

    # 使用 ImageNet 的 RGB 通道均值和标准差，进行标准化。
    steps.append(T.ToTensor())  # 转为 Tensor 并归一化，x = x / 255。
    steps.append(
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )  # 按通道标准化。
    )
    return T.Compose(steps)  # 对图像施加变换的 Pipeline
