"""在本机 CPU 上运行双模型演示，上传原图只保留在内存中。"""

import argparse
import asyncio
import os
import random
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import uvicorn
from PIL import Image
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from core.common import LABELS_CHINESE, LABELS, ROOT
from core.predictor import DEFAULT_RUNS, predict_both
from core.preprocessing import PROFILES

MAX_BYTES = 20 * 1024 * 1024
EXAMPLES = ROOT / "demo/examples"
DATASET = ROOT / "datasets/signs_clean"
SPLITS = ("train", "valid", "test")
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


def classify(data, runs, profile=None):
    """校验上传图片的格式、尺寸和完整性，再调用两个模型分类。"""
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP", "BMP")) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError
            image.verify()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return {
            "error": "图片无法读取或尺寸过大，请换一张 JPG、PNG、WebP 或 BMP 图片。"
        }

    return predict_both(data, runs, profile=profile)


def build_demo(runs=DEFAULT_RUNS, profile=None):
    """创建演示应用，注册预测、样本抽查和静态资源路由。"""
    @asynccontextmanager
    async def lifespan(app):
        """在应用启动时创建推理线程池，关闭时释放资源。"""
        # Paddle 的初始化、缓存及后续推理保持在同一个线程。
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="zodiac") as worker:
            app.state.worker = worker
            yield

    async def upload(request):
        """分块接收图片并限制上传大小，将分类任务交给推理线程执行。"""
        # 分块检查文件大小，超出上限时立即停止读取。
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_BYTES:
                return JSONResponse(
                    {"error": "请选择不超过 20 MB 的图片。"}, status_code=413
                )
            data.extend(chunk)

        result = await asyncio.get_running_loop().run_in_executor(
            request.app.state.worker,
            classify,
            bytes(data),
            runs,
            profile,
        )
        return JSONResponse(result, status_code=400 if "error" in result else 200)

    async def samples(request):
        """返回按文件名排序的演示图片列表。"""
        names = sorted(
            path.name
            for path in EXAMPLES.glob("*")
            if path.suffix.lower() in IMAGE_TYPES
            and path.is_file()
            and not path.is_symlink()
        )
        return JSONResponse(names)

    routes = [
        Route("/predict", upload, methods=["POST"]),
        Route("/samples", samples),
        Route("/review/{split}", review),
        Route("/review/{split}/{label}/{name:path}", review_image),
    ]
    if EXAMPLES.is_dir():
        routes.append(Mount("/samples", app=StaticFiles(directory=EXAMPLES)))

    # 根路径放在最后，避免静态文件路由拦截预测和示例接口。
    routes.append(
        Mount("/", app=StaticFiles(directory=ROOT / "demo/static", html=True))
    )
    return Starlette(lifespan=lifespan, routes=routes)


def main():
    """启动本地演示服务，可选自动打开浏览器。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resnet-dir", default=DEFAULT_RUNS["resnet50"])
    parser.add_argument("--vgg-dir", default=DEFAULT_RUNS["vgg16"])
    parser.add_argument("--input-profile", choices=PROFILES)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--open", action="store_true", help="自动打开浏览器")
    args = parser.parse_args()

    runs = {"resnet50": args.resnet_dir, "vgg16": args.vgg_dir}
    app = build_demo(runs, args.input_profile)
    config = uvicorn.Config(app, host="127.0.0.1", port=args.port)
    server = uvicorn.Server(config)

    with config.bind_socket() as sock:
        sock.listen()
        if args.open:
            webbrowser.open(f"http://127.0.0.1:{args.port}/")
        try:
            server.run(sockets=[sock])
        except KeyboardInterrupt:
            pass
