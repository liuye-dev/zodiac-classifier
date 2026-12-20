"""准备数据功能：清洗原始数据集，以及检查清洗后的数据集。"""

import argparse
import hashlib
import os
import shutil
from collections import Counter, defaultdict
from itertools import combinations

from core.common import LABELS, project_path

SPLITS = ("train", "valid", "test")


def main():
    args = parse_args()

    if args.clean:
        clean_data(args.source, args.target)
    else:
        check_data(args.target)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--clean", action="store_true", help="清洗原始图片，生成新数据集")
    mode.add_argument(
        "--check", action="store_true", help="统计各类数量并检查跨集合重复"
    )

    parser.add_argument(
        "--source",
        default="datasets/signs",
        help="清洗时的原始目录，默认为 datasets/signs",
    )
    parser.add_argument(
        "--target",
        default="datasets/signs_clean",
        help="清洗输出目录或待检查目录，默认为 datasets/signs_clean",
    )
    args = parser.parse_args()

    if args.check and args.source is not None:
        parser.error("--source 仅用于 --clean，检查其他目录请使用 --target")

    return args


def group_images(root):
    """检查目录，按文件内容分组，单独记录无法解码的图片。"""
    from core.dataset import build_dataset
    from core.preprocessing import load_rgb

    groups = defaultdict(list)
    unreadable = []

    # 同类重复保留第一张，优先级为 test、valid、train。
    for split in ("test", "valid", "train"):
        folder = root / split
        if not folder.is_dir():
            raise FileNotFoundError(f"缺少数据目录：{folder}")

        for path in folder.iterdir():
            if (
                path.is_dir()
                and not path.name.startswith(".")
                and path.name not in LABELS
            ):
                raise ValueError(f"未知类别目录：{path}")

        for path, label in build_dataset(root, split):
            try:
                load_rgb(path)
            except Exception:
                unreadable.append(path)
                continue

            digest = hashlib.sha256(path.read_bytes()).digest()
            groups[digest].append((split, path, LABELS[label]))

    return groups.values(), unreadable


def clean_data(source, destination):
    """剔除坏图、标签冲突和同类重复，按原划分保存剩余图片。"""
    source = project_path(source).resolve()
    destination = project_path(destination).resolve()
    if destination == source or source in destination.parents:
        raise ValueError("清洗目标不能等于源目录或位于源目录内部")
    if destination.exists():
        raise FileExistsError(f"目标已存在：{destination}")

    groups, unreadable = group_images(source)
    kept = []
    conflicts = duplicates = 0

    for entries in groups:
        if len({name for _, _, name in entries}) > 1:
            conflicts += 1
            continue

        kept.append(entries[0])
        duplicates += len(entries) - 1

    # 先确认筛选结果完整，避免留下缺少类别的输出目录。
    present = {(split, name) for split, _, name in kept}
    for split in SPLITS:
        for name in LABELS:
            if (split, name) not in present:
                raise ValueError(f"清洗后没有有效图片：{split}/{name}")

    for _, path, _ in kept:
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)

    print(
        f"损坏图片：{len(unreadable)} 张，标签冲突：{conflicts} 组，同类重复：{duplicates} 张"
    )
    print(f"保留图片：{len(kept)} 张，输出目录：{destination}")


def check_data(target):
    """只读统计各类样本，报告损坏图片、空类别和跨集合重复。"""
    groups, unreadable = group_images(project_path(target))
    counts = {split: Counter() for split in SPLITS}
    duplicates = 0

    for path in unreadable:
        print(f"无法读取图片：{path}")

    for entries in groups:
        for split, _, name in entries:
            counts[split][name] += 1

        # 同组文件内容完全相同，只报告分属不同集合的文件对。
        for (split_a, first, _), (split_b, second, _) in combinations(entries, 2):
            if split_a != split_b:
                print(f"重复：{first} <-> {second}")
                duplicates += 1

    print_counts(counts)
    print(f"跨集合重复文件：{duplicates} 对")
    empty = [
        f"{split}/{name}"
        for split in SPLITS
        for name in LABELS
        if counts[split][name] == 0
    ]
    if empty:
        print("缺失或没有有效图片的类别：" + ", ".join(empty))
    if unreadable or empty or duplicates:
        raise SystemExit("数据检查未通过，请处理上述问题后再训练。")


def print_counts(counts):
    """按类别列出训练、验证和测试样本量，并汇总各列。"""
    row = "{:<10}{:>8}{:>8}{:>8}{:>8}"
    print(row.format("class", *SPLITS, "total"))
    for name in LABELS:
        sizes = [counts[split][name] for split in SPLITS]
        print(row.format(name, *sizes, sum(sizes)))

    totals = [sum(counts[split].values()) for split in SPLITS]
    print(row.format("total", *totals, sum(totals)))


if __name__ == "__main__":
    main()
