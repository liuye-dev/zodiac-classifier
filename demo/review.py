"""数据集抽查页面的分类采样和图片访问。"""

import os
import random
from pathlib import Path

from starlette.exceptions import HTTPException
from starlette.responses import FileResponse, JSONResponse

from core.common import LABELS, LABELS_CHINESE, ROOT, SPLITS

DATASET = ROOT / "datasets/signs_clean"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def image_names(folder):
    """递归列出图片的相对路径，跳过符号链接。"""
    # 使用目录项自带的文件类型，避免每次换组都逐张读取文件属性。
    if not folder.is_dir() or folder.is_symlink():
        return
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                for name in image_names(folder / entry.name):
                    yield f"{entry.name}/{name}"
            elif (
                entry.is_file(follow_symlinks=False)
                and Path(entry.name).suffix.lower() in IMAGE_TYPES
            ):
                yield entry.name


def review(request):
    """从指定子集的每个类别随机抽取至多三张图片供人工检查。"""
    split = request.path_params["split"]
    if split not in SPLITS:
        raise HTTPException(404)

    # 一次抽完十二类，前端翻页时保留同一批样本和选择。
    rows = []
    for label, chinese in zip(LABELS, LABELS_CHINESE):
        folder = DATASET / split / label
        files = list(image_names(folder))
        rows.append(
            {
                "label": label,
                "chinese": chinese,
                "images": random.sample(files, min(3, len(files))),
            }
        )
    return JSONResponse(rows, headers={"Cache-Control": "no-store"})


def review_image(request):
    """校验图片路径并返回指定类别目录中的样本文件。"""
    params = request.path_params
    if params["split"] not in SPLITS or params["label"] not in LABELS:
        raise HTTPException(404)
    folder = DATASET / params["split"] / params["label"]
    name = Path(params["name"])
    if name.anchor or ".." in name.parts or name.suffix.lower() not in IMAGE_TYPES:
        raise HTTPException(404)
    path = (folder / name).resolve()
    if (
        not path.is_relative_to(folder)
        or path.suffix.lower() not in IMAGE_TYPES
        or not path.is_file()
    ):
        raise HTTPException(404)
    return FileResponse(path)
