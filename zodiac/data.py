from pathlib import Path

import numpy as np
import paddle
from PIL import Image, ImageOps
from paddle.vision import transforms as T

from .common import LABELS

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def load_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def scan_split(root, split, verify=False):
    folder = Path(root) / split
    if not folder.is_dir():
        raise FileNotFoundError(f'缺少数据目录：{folder}')
    unknown = [p.name for p in folder.iterdir()
               if p.is_dir() and p.name not in LABELS and not p.name.startswith('.')]
    if unknown:
        raise ValueError(f'未知类别目录：{unknown}；允许的名称：{LABELS}')
    samples, counts = [], {}
    for label, name in enumerate(LABELS):
        category = folder / name
        files = sorted(p for p in category.rglob('*')
                       if p.is_file() and p.suffix.lower() in EXTENSIONS) if category.is_dir() else []
        if not files:
            raise ValueError(f'类别没有图片：{category}')
        for path in files:
            if verify:
                try:
                    load_rgb(path).load()
                except Exception as exc:
                    raise ValueError(f'无法读取图片：{path}') from exc
            samples.append((path, label))
        counts[name] = len(files)
    return samples, counts


def build_transform(training=False, image_size=224):
    steps = [T.RandomResizedCrop(image_size), T.RandomHorizontalFlip(0.5),
             T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)] if training else [
                 T.Resize(256), T.CenterCrop(image_size)]
    return T.Compose(steps + [T.ToTensor(), T.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


class ZodiacDataset(paddle.io.Dataset):
    def __init__(self, root, split, image_size=224):
        super().__init__()
        self.samples, self.counts = scan_split(root, split)
        self.transform = build_transform(split == 'train', image_size)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return self.transform(load_rgb(path)), np.int64(label)

    def __len__(self):
        return len(self.samples)
