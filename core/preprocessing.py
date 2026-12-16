"""训练、评估和单图预测共用的图片读取与变换。"""

from PIL import Image, ImageOps

LEGACY = 'legacy-rgb-v1'
ALPHA_WHITE = 'alpha-white-v1'
PROFILES = (LEGACY, ALPHA_WHITE)


def input_profile(cfg, *, inference=False, override=None):
    """训练和轮内验证遵循实验配置，独立评估和预测默认合成白底。"""
    if inference:
        profile = override or ALPHA_WHITE
    else:
        # 早期实验直接转 RGB，当时的配置没有记录读图方式。
        profile = cfg.get('input_profile', LEGACY)

    if profile not in PROFILES:
        raise ValueError(f'未知图片读取方式：{profile}')
    return profile


def load_rgb(path, profile=ALPHA_WHITE):
    """按 EXIF 校正方向，返回三通道 RGB 图片。"""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)

        # 透明度可能来自 Alpha 通道，也可能由调色板中的透明色指定。
        # 先合成白底再转 RGB，避免原本透明的区域露出隐藏底色。
        if profile == ALPHA_WHITE and ('A' in image.getbands() or 'transparency' in image.info):
            rgba = image.convert('RGBA')
            background = Image.new('RGBA', rgba.size, 'white')
            return Image.alpha_composite(background, rgba).convert('RGB')

        return image.convert('RGB')


def build_transform(training=False, image_size=224):
    """生成训练或评估所需的变换，输出形状为 [通道, 高度, 宽度]。"""
    from paddle.vision import transforms as T

    if training:
        # 随机改变主体的大小、位置和颜色，增加训练样本的多样性。
        steps = [
            T.RandomResizedCrop(image_size),
            T.RandomHorizontalFlip(0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        ]
    else:
        # 验证、测试和预测使用同一套固定裁剪，便于比较不同模型。
        steps = [
            T.Resize(256),
            T.CenterCrop(image_size),
        ]

    # 使用 ImageNet 的 RGB 通道均值和标准差，与预训练模型的输入约定一致。
    steps.append(T.ToTensor())
    steps.append(
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
    )
    return T.Compose(steps)
