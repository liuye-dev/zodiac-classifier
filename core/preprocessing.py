"""预处理功能。"""

from PIL import Image, ImageOps


def load_rgb(path):
    """
    按 EXIF 校正方向，直接转换为三通道 RGB 图片。
    EXIF（可交换图像文件格式）是用于在图像文件中存储元数据的标准。
    根据 EXIF 中记录的方向信息，自动校正图片方向。
    """
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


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
    return T.Compose(steps)
