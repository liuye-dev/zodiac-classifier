"""清洗原始图片或检查已有数据集"""

import argparse
import hashlib
import os
import shutil
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from typing import NamedTuple

from core.common import LABELS, SPLITS, project_path


# 样本类
class Sample(NamedTuple):
    split: str
    path: Path
    label: str


def main():
    args = parse_args()

    if args.clean:
        clean_data(args.source or "datasets/signs", args.target)
    else:
        check_data(args.target)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--clean", action="store_true", help="清洗原始图片，生成新数据集")
    mode.add_argument(
        "--check", action="store_true", help="统计各类数量并检查跨集合重复"
    )

    parser.add_argument("--source", help="清洗时的原始目录，默认为 datasets/signs")
    parser.add_argument(
        "--target",
        default="datasets/signs_clean",
        help="清洗输出目录或待检查目录，默认为 datasets/signs_clean",
    )
    args = parser.parse_args()

    if args.check and args.source is not None:
        parser.error("--source 仅用于 --clean，检查其他目录请使用 --target")

    return args


def clean_data(source, destination):
    """剔除坏图、标签冲突和同类重复，按原划分保存剩余图片"""
    source = project_path(source).resolve()
    destination = project_path(destination).resolve()
    if destination.is_relative_to(source):
        raise ValueError("清洗目标不能等于源目录或位于源目录内部")
    if destination.exists():
        raise FileExistsError(f"目标已存在：{destination}")

    # gruop：按照文件内容分好的图片组
    # unreadable：无法正常读取的图片路径列表

    """
    A.jpg    鼠
    B.jpg    鼠    与 A 内容相同
    C.jpg    牛
    D.jpg    马    与 C 内容相同
    E.jpg    虎
    F.jpg    损坏

    groups = [
        [A, B],
        [C, D],
        [E]
    ]

    unreadable = [F]

    kept = [A, E]
    conflicts = 1
    duplicates = 1

    重复图片的保留优先级为 test > valid > train
    """
    groups, unreadable = group_images(source)
    kept, conflicts, duplicates = select_samples(groups)

    # 先检查所有类别，再写文件，避免留下不完整的数据集
    missing = missing_categories({(sample.split, sample.label) for sample in kept})
    if missing:
        raise ValueError(f"清洗后没有有效图片：{missing[0]}")

    for sample in kept:
        target = destination / sample.path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(sample.path, target)
        except OSError:
            shutil.copy2(sample.path, target)

    print(
        f"损坏图片：{len(unreadable)} 张，标签冲突：{conflicts} 组，同类重复：{duplicates} 张"
    )
    print(f"保留图片：{len(kept)} 张，输出目录：{destination}")


def group_images(root):
    """检查目录，按文件内容分组，单独记录无法解码的图片"""
    from core.dataset import build_dataset
    from core.preprocessing import load_rgb

    # 一种特殊的字典，当访问一个不存在的键时，会自动创建一个空列表
    # K 是图片哈希值摘要，V 是图片样本（自定义的类） List，
    groups = defaultdict(list)
    unreadable = []  # 路径 List

    # 同类重复保留第一张，优先级为 test、valid、train
    # 遍历顺序决定了保留优先级，因为 kept.append(group[0])
    for split in ("test", "valid", "train"):
        folder = root / split
        if not folder.is_dir():
            raise FileNotFoundError(f"缺少数据目录：{folder}")

        for path in folder.iterdir():
            if path.name.startswith(".") or not path.is_dir():
                continue
            if path.name not in LABELS:
                raise ValueError(f"未知类别目录：{path}")

        # 解包二元组
        for path, label in build_dataset(root, split):
            try:
                data = path.read_bytes()
                load_rgb(data)
            except Exception:
                unreadable.append(path)
                continue

            digest = hashlib.sha256(data).digest()
            """
            Sample(
            split="train",
            path=Path("train/tiger/001.jpg"),
            label="tiger")
            """
            groups[digest].append(Sample(split, path, LABELS[label]))

    return groups.values(), unreadable


def select_samples(groups):
    """同图不同标签时整组丢弃，标签一致时只保留优先级最高的一张"""
    kept = []
    conflicts = duplicates = 0
    for group in groups:
        labels = {sample.label for sample in group}
        if len(labels) > 1:
            conflicts += 1
            continue

        kept.append(group[0])
        duplicates += len(group) - 1

    return kept, conflicts, duplicates


def check_data(target):
    """只读统计各类样本，报告损坏图片、空类别和跨集合重复"""
    groups, unreadable = group_images(project_path(target))
    counts = Counter()
    duplicates = 0

    for path in unreadable:
        print(f"无法读取图片：{path}")

    for group in groups:
        counts.update((sample.split, sample.label) for sample in group)
        for first, second in combinations(group, 2):
            if first.split != second.split:
                print(f"重复：{first.path} <-> {second.path}")
                duplicates += 1

    print_counts(counts)
    print(f"跨集合重复文件：{duplicates} 对")
    empty = missing_categories(counts)
    if empty:
        print("缺失或没有有效图片的类别：" + ", ".join(empty))
    if unreadable or empty or duplicates:
        raise SystemExit("数据检查未通过，请处理上述问题后再训练")


def print_counts(counts):
    """按类别列出训练、验证和测试样本量，并汇总各列"""
    row = "{:<10}{:>8}{:>8}{:>8}{:>8}"
    print(row.format("class", *SPLITS, "total"))
    for name in LABELS:
        sizes = [counts[split, name] for split in SPLITS]
        print(row.format(name, *sizes, sum(sizes)))

    totals = [sum(counts[split, name] for name in LABELS) for split in SPLITS]
    print(row.format("total", *totals, sum(totals)))


def missing_categories(present):
    """按集合和生肖顺序列出没有有效样本的目录"""
    return [
        f"{split}/{label}"
        for split, label in product(SPLITS, LABELS)
        if (split, label) not in present
    ]


if __name__ == "__main__":
    main()
