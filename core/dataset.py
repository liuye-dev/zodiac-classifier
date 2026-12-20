"""按统一的类别顺序收集图片路径，在取样时读取图片。"""

from pathlib import Path

import numpy as np
import paddle

from .common import LABELS
from .preprocessing import ALPHA_WHITE, build_transform, load_rgb

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def scan_split(root, split, verify=False):
    """收集一个数据子集中的 (路径, 类别编号)，并统计各类样本数。"""
    folder = Path(root) / split
    if not folder.is_dir():
        raise FileNotFoundError(f'缺少数据目录：{folder}')

    unknown = [
        path.name
        for path in folder.iterdir()
        if path.is_dir() and path.name not in LABELS and not path.name.startswith('.')
    ]
    if unknown:
        raise ValueError(f'未知类别目录：{unknown}；允许的名称：{LABELS}')

    samples = []
    counts = {}

    # 类别编号必须和模型输出的顺序一致，不能依赖文件系统的目录顺序。
    for label, name in enumerate(LABELS):
        category = folder / name
        if not category.is_dir():
            raise ValueError(f'类别没有图片：{category}')

        files = sorted(
            path for path in category.rglob('*')
            if path.is_file() and path.suffix.lower() in EXTENSIONS
        )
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
    """只保存路径和标签，每次取训练样本时重新应用随机增强。"""

    def __init__(self, root, split, image_size=224, profile=ALPHA_WHITE):
        """收集指定子集的图片路径和标签，并设置图像变换。"""
        super().__init__()
        self.samples, _ = scan_split(root, split)
        self.profile = profile
        self.transform = build_transform(training=(split == 'train'), image_size=image_size)

    def __getitem__(self, index):
        """按索引读取并变换图片，返回图像张量和类别编号。"""
        path, label = self.samples[index]
        image = load_rgb(path, self.profile)
        return self.transform(image), np.int64(label)

    def __len__(self):
        """返回当前子集的样本总数。"""
        return len(self.samples)
