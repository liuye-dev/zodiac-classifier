"""校验并安装成员 4 交付的 VGG16-07 模型包，不覆盖已有的不同文件。"""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from zodiac.common import ROOT

MANIFEST_HASH = '2dd633519000218bc67db366d77a33050ab17de87400c3bdbf5385687375cd34'
HANDOFF = Path('outputs/vgg16-07/handoff')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def install(archive, root=ROOT):
    with zipfile.ZipFile(archive) as package, tempfile.TemporaryDirectory(dir=root) as tmp:
        raw = package.read('manifest.json')
        if hashlib.sha256(raw).hexdigest() != MANIFEST_HASH:
            raise ValueError('交接清单与已确认的 VGG16-07 版本不一致')
        manifest = json.loads(raw)
        # 只读取已固定摘要的清单中的文件，先全部校验，再安装。
        files = dict(manifest['files'])
        files['manifest.json'] = {'size': len(raw), 'sha256': MANIFEST_HASH}
        pending = []
        for i, (name, info) in enumerate(files.items()):
            relative = HANDOFF / name if name in ('README.txt', 'manifest.json') else Path(name)
            target = root / relative
            if not target.resolve().is_relative_to(root.resolve()):
                raise ValueError(f'目标路径超出项目目录：{target}')
            if package.getinfo(name).file_size != info['size']:
                raise ValueError(f'大小不符：{name}')
            staged = Path(tmp) / str(i)
            with package.open(name) as source, staged.open('wb') as output:
                shutil.copyfileobj(source, output)
            if digest(staged) != info['sha256']:
                raise ValueError(f'SHA-256 校验失败：{name}')
            if target.exists():
                if digest(target) != info['sha256']:
                    raise FileExistsError(f'已有不同内容，停止安装：{relative}')
            else:
                pending.append((staged, target))
        for staged, target in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.rename(target)
        print(f'已校验 {len(files)} 个文件，新增 {len(pending)} 个。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='成员 4 提供的 vgg16-model.zip')
    try:
        install(parser.parse_args().archive)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
