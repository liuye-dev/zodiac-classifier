"""提供准备数据功能：清洗原始数据集，以及检查清洗后的数据集。"""

import argparse
import hashlib
import os
import shutil
from collections import defaultdict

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


def file_hash(path):
    """按文件内容计算 SHA-256，文件名和所在目录不影响结果。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_data(source, destination):
    """保留原始划分，排除标签冲突和重复图片，写入新目录。"""
    source = project_path(source).resolve()
    destination = project_path(destination).resolve()

    if source == destination or source in destination.parents:
        raise ValueError("清洗目标不能等于源目录或位于源目录内部")
    if destination.exists():
        raise FileExistsError(f"目标已存在：{destination}")

    # 先扫描全部集合，再决定每组保留哪一张，避免漏掉跨集合的标签冲突。
    groups, invalid = group_images(source)

    # 输出目录沿用原来的集合和类别结构。
    counts = {}
    for split in SPLITS:
        counts[split] = dict.fromkeys(LABELS, 0)
        for name in LABELS:
            (destination / split / name).mkdir(parents=True, exist_ok=True)

    conflict_groups = 0
    duplicates = 0

    for entries in groups.values():
        # 同一张图对应多个生肖时，无法确定正确标签，整组排除。
        labels = {label for _, _, label in entries}
        if len(labels) > 1:
            conflict_groups += 1
            continue

        split, path, label = entries[0]
        target = destination / path.relative_to(source)

        # 优先创建硬链接以节省空间，跨文件系统等情况下改用复制。
        try:
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)

        counts[split][LABELS[label]] += 1
        duplicates += len(entries) - 1

    for split, by_label in counts.items():
        empty = [name for name, count in by_label.items() if count == 0]
        if empty:
            raise ValueError(f"{split} 清洗后存在空类别：{empty}")

    kept = sum(sum(by_label.values()) for by_label in counts.values())
    print(
        f"损坏图片：{invalid} 张，标签冲突：{conflict_groups} 组，同类重复：{duplicates} 张"
    )
    print(f"保留图片：{kept} 张，输出目录：{destination}")


def group_images(source):
    """跳过无法解码的图片，将内容相同的文件归为一组。"""
    from core.dataset import scan_split
    from core.preprocessing import load_rgb

    groups = defaultdict(list)
    invalid = 0

    # 同类重复只保留组内第一张，优先保留测试集，其次是验证集。
    for split in ("test", "valid", "train"):
        samples, _ = scan_split(source, split)

        for path, label in samples:
            try:
                load_rgb(path).load()
            except Exception:
                invalid += 1
                continue

            groups[file_hash(path)].append((split, path, label))

    return groups, invalid


def check_data(target):
    """只读检查各集合的目录、图片可读性和跨集合重复。"""
    from core.dataset import scan_split

    root = project_path(target)
    counts = {}
    seen = defaultdict(list)
    duplicate_pairs = []

    for split in SPLITS:
        samples, counts[split] = scan_split(root, split, verify=True)

        # 只有同一文件出现在不同集合时，才计为跨集合重复。
        for path, _ in samples:
            previous = seen[file_hash(path)]
            for other_split, other_path in previous:
                if other_split != split:
                    duplicate_pairs.append((other_path, path))
            previous.append((split, path))

    print_counts(counts)
    print(f"跨集合重复文件：{len(duplicate_pairs)} 对")
    if duplicate_pairs:
        for first, second in duplicate_pairs:
            print(f"重复：{first} <-> {second}")
        raise SystemExit("发现跨集合重复文件，请人工处理后再训练。")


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
