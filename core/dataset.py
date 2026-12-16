from pathlib import Path

import numpy as np
import paddle
from .preprocessing import ALPHA_WHITE, build_transform, load_rgb

from core.common import LABELS

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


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


class ZodiacDataset(paddle.io.Dataset):
    def __init__(self, root, split, image_size=224, profile=ALPHA_WHITE):
        super().__init__()
        self.samples, _ = scan_split(root, split)
        self.profile = profile
        self.transform = build_transform(split == 'train', image_size)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return self.transform(load_rgb(path, self.profile)), np.int64(label)

    def __len__(self):
        return len(self.samples)
