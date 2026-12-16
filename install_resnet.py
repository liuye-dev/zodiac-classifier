"""从成员 3 的原始交接包安装 ResNet50-02 和验证记录。"""
import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

from install_vgg import digest
from zodiac.common import ROOT

ARCHIVE_SHA256 = 'e609ef274bb758464a869189199eb4d5ed463c07e7cdbd365dbdbec6548c6005'
WEIGHT_SHA256 = '5eef2aad0bb9a62a657e5c9ff4619cb277dd21de1066377f8dc945e0bc023272'
RUN = Path('outputs/resnet50-02')


def install(archive, root=ROOT):
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError('请使用成员 3 原始的 resnet50-for-member-6.zip，文件摘要不符')
    destination = root / RUN
    if not destination.resolve().is_relative_to(root.resolve()):
        raise ValueError('模型目录超出项目范围')
    with zipfile.ZipFile(archive) as package, tempfile.TemporaryDirectory(dir=root) as tmp:
        for name in package.namelist():
            if name.startswith(RUN.as_posix() + '/') and not Path(name).name.startswith('last.'):
                package.extract(name, tmp)
        staged = Path(tmp) / RUN
        if digest(staged / 'best.pdparams') != WEIGHT_SHA256:
            raise ValueError('ResNet50-02 最佳权重校验失败')
        pending = []
        for source in staged.rglob('*'):
            if not source.is_file():
                continue
            target = destination / source.relative_to(staged)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError(f'目标路径超出实验目录：{target}')
            if target.exists():
                if digest(target) != digest(source):
                    raise FileExistsError(f'已有不同内容，停止安装：{target}')
            else:
                pending.append((source, target))
        for source, target in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(source, target)
        print(f'ResNet50-02 校验通过，新增 {len(pending)} 个文件。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    try:
        install(parser.parse_args().archive)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
