"""检查图片和重复文件，或从原始数据创建清洗后的数据集。"""
import argparse
import hashlib
import os
import shutil
from collections import defaultdict
from zodiac.common import LABELS, project_path


def clean_data(source, destination):
    from zodiac.data import scan_split, load_rgb
    source, destination = project_path(source).resolve(), project_path(destination).resolve()
    if source == destination or source in destination.parents:
        raise ValueError("清洗目标不能等于源目录或位于源目录内部")
    if destination.exists():
        raise FileExistsError(f'目标已存在：{destination}')
    groups = defaultdict(list)
    report = dict(source=str(source), invalid=[], conflicts=[], duplicates=[], counts={})
    # 优先保留测试集和验证集，避免训练集重复图污染评价。
    for split in ['test', 'valid', 'train']:
        samples, _ = scan_split(source, split)
        for path, label in samples:
            try:
                load_rgb(path).load()
            except Exception as exc:
                report['invalid'].append({'path': str(path.relative_to(source)), 'error': str(exc)})
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            groups[digest].append((split, path, label))
    for split in ['train', 'valid', 'test']:
        report['counts'][split] = {name: 0 for name in LABELS}
        for name in LABELS:
            (destination / split / name).mkdir(parents=True, exist_ok=True)
    for entries in groups.values():
        if len({e[2] for e in entries}) > 1:
            report['conflicts'].append([str(e[1].relative_to(source)) for e in entries])
            continue
        split, path, label = entries[0]
        target = destination / path.relative_to(source)
        try:
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)
        report['counts'][split][LABELS[label]] += 1
        for _, duplicate, _ in entries[1:]:
            report['duplicates'].append({'kept': str(path.relative_to(source)),
                                         'excluded': str(duplicate.relative_to(source))})
    for split, counts in report['counts'].items():
        print(split, sum(counts.values()), flush=True)
    print('invalid:', len(report['invalid']), 'conflict groups:', len(report['conflicts']),
          'duplicates:', len(report['duplicates']), flush=True)
    return report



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
    elif args.source:
        parser.error('--source 必须配合 --clean 使用')
    from zodiac.data import scan_split
    root = project_path(args.data_dir)
    stats, hashes, duplicates = {}, {}, []
    for split in ('train', 'valid', 'test'):
        samples, counts = scan_split(root, split, verify=True)
        stats[split] = {'total': len(samples), 'classes': counts}
        if args.check_duplicates:
            for path, _ in samples:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                previous = hashes.setdefault(digest, [])
                duplicates.extend({'first': str(other), 'second': str(path)}
                                  for other_split, other in previous if other_split != split)
                previous.append((split, path))
    for split, info in stats.items():
        print(f'{split}: {info["total"]} 张，{info["classes"]}')
    if args.check_duplicates:
        print(f'跨集合重复文件：{len(duplicates)} 对')
    if duplicates:
        for pair in duplicates:
            print(f"重复：{pair['first']} <-> {pair['second']}")
        raise SystemExit(f'发现 {len(duplicates)} 对跨集合重复文件，请人工处理后再训练。')


if __name__ == '__main__':
    main()
