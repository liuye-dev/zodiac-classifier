"""训练和推理共享图像解码、增强与归一化。"""
from PIL import Image, ImageOps

LEGACY = 'legacy-rgb-v1'
ALPHA_WHITE = 'alpha-white-v1'
PROFILES = (LEGACY, ALPHA_WHITE)


def input_profile(cfg, *, inference=False, override=None):
    # 未记录读图方式的旧权重来自直接转 RGB 的历史训练。
    profile = cfg.get('input_profile', LEGACY)
    if inference:
        profile = override or ALPHA_WHITE
    if profile not in PROFILES:
        raise ValueError(f'未知图片读取方式：{profile}')
    return profile


def load_rgb(path, profile=ALPHA_WHITE):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if profile == ALPHA_WHITE and ('A' in image.getbands() or 'transparency' in image.info):
            rgba = image.convert('RGBA')
            background = Image.new('RGBA', rgba.size, 'white')
            return Image.alpha_composite(background, rgba).convert('RGB')
        return image.convert('RGB')


def build_transform(training=False, image_size=224):
    from paddle.vision import transforms as T

    steps = [T.RandomResizedCrop(image_size), T.RandomHorizontalFlip(0.5),
             T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)] if training else [
                 T.Resize(256), T.CenterCrop(image_size)]
    return T.Compose(steps + [T.ToTensor(), T.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
