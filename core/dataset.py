"""按统一的类别顺序收集图片路径，在取样时读取图片"""

from pathlib import Path

import numpy as np
import paddle

from .common import LABELS, project_path
from .preprocessing import build_transform, load_rgb

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def build_dataset(root, split):
    """
    按 LABELS 的顺序建立图片路径与类别编号的对应关系
    例如：/path/to/image -> 0，0 为鼠的类别编号
    """
    dataset_split = Path(root) / split
    samples = []  # 内部是二元组

    # label 为类别编号，name 为类别名，如：0 -> ratt
    for label, name in enumerate(LABELS):
        cur_zodiac = dataset_split / name
        # 递归遍历所有层级，找到所有图片
        for path in sorted(cur_zodiac.rglob("*")):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                samples.append((path, label))

    return samples


class ZodiacDataset(paddle.io.Dataset):
    """只保存路径和标签，每次取训练样本时重新应用随机增强"""

    def __init__(self, root, split, image_size=224):
        """收集指定子集的图片路径和标签，并设置图像变换"""
        super().__init__()
        self.samples = build_dataset(root, split)
        self.transform = build_transform(
            training=(split == "train"), image_size=image_size
        )

    def __getitem__(self, index):
        """按索引读取并变换图片，返回图像张量和类别编号"""
        path, label = self.samples[index]
        image = load_rgb(path)
        # 类别标签要转换为 64 位整数类型，使得 Loss 正常计算
        return self.transform(image), np.int64(label)

    def __len__(self):
        """返回当前子集的样本总数"""
        return len(self.samples)


def build_loader(cfg, split):
    """训练时打乱样本，验证和测试时按索引顺序加载"""
    dataset = ZodiacDataset(project_path(cfg["data_dir"]), split, cfg["image_size"])
    if len(dataset) == 0:
        raise ValueError(
            f"数据集 {split} 为空，请检查数据目录或运行 python -m prepare_data --check"
        )

    return paddle.io.DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=(split == "train"),
        num_workers=cfg["num_workers"],
    )
