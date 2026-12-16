"""检查图片和重复文件，或从原始数据创建清洗后的数据集。"""

import argparse
import hashlib
import os
import shutil
from collections import defaultdict

from core.common import LABELS, project_path


def clean_data(source, destination):
    from core.dataset import scan_split
    from core.preprocessing import load_rgb

    source = project_path(source).resolve()
    destination = project_path(destination).resolve()

    if source == destination or source in destination.parents:
        raise ValueError("清洗目标不能等于源目录或位于源目录内部")
    if destination.exists():
        raise FileExistsError(f'目标已存在：{destination}')

    groups = defaultdict(list)
    invalid = conflicts = duplicates = 0
    counts = {}

    # 优先保留测试集和验证集，避免训练集重复图污染评价。
    for split in ['test', 'valid', 'train']:
        samples, _ = scan_split(source, split)
        for path, label in samples:
            try:
                load_rgb(path).load()
            except Exception:  # 跳过无法解码的图片，继续清洗其余样本。
                invalid += 1
                continue

            # 按文件内容分组，文件名不同的相同图片也能匹配。
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            groups[digest].append((split, path, label))

    for split in ['train', 'valid', 'test']:
        counts[split] = {name: 0 for name in LABELS}
        for name in LABELS:
            (destination / split / name).mkdir(parents=True, exist_ok=True)

    for entries in groups.values():
        # 同一份文件标成多个生肖时整组排除，避免引入错误标签。
        if len({label for _, _, label in entries}) > 1:
            conflicts += 1
            continue

        split, path, label = entries[0]
        target = destination / path.relative_to(source)
        try:
            # 硬链接避免重复占用磁盘，跨文件系统时回退到复制。
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)

        counts[split][LABELS[label]] += 1
        duplicates += len(entries) - 1

    for split, by_label in counts.items():
        empty = [name for name, count in by_label.items() if not count]
        if empty:
            raise ValueError(f'{split} 清洗后存在空类别：{empty}')
        print(f'{split}: {sum(by_label.values())} 张，{by_label}', flush=True)

    print(
        f'invalid: {invalid} conflict groups: {conflicts} duplicates: {duplicates}',
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='datasets/signs_clean')
    parser.add_argument('--check-duplicates', action='store_true', help='检查跨集合完全相同的文件')
    parser.add_argument('--clean', action='store_true', help='先从 --source 清洗到 --data-dir，再检查结果')
    parser.add_argument('--source', help='清洗时的原始数据目录，配合 --clean 使用')
    args = parser.parse_args()

    if args.clean:
        if not args.source:
            parser.error('--clean 必须指定 --source')
        clean_data(args.source, args.data_dir)
        if not args.check_duplicates:
            return
    elif args.source:
        parser.error('--source 必须配合 --clean 使用')

    from core.dataset import scan_split

    root = project_path(args.data_dir)
    hashes = {}
    duplicates = []

    for split in ('train', 'valid', 'test'):
        samples, counts = scan_split(root, split, verify=not args.clean)
        if not args.clean:
            print(f'{split}: {len(samples)} 张，{counts}')

        if not args.check_duplicates:
            continue

        # 独立检查只报告跨集合重复，便于排查训练集与测试集之间的数据泄漏。
        for path, _ in samples:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            previous = hashes.setdefault(digest, [])
            for other_split, other in previous:
                if other_split != split:
                    duplicates.append((other, path))
            previous.append((split, path))

    if args.check_duplicates:
        print(f'跨集合重复文件：{len(duplicates)} 对')
    if duplicates:
        for first, second in duplicates:
            print(f'重复：{first} <-> {second}')
        raise SystemExit(f'发现 {len(duplicates)} 对跨集合重复文件，请人工处理后再训练。')


if __name__ == '__main__':
    main()
