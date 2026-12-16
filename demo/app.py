"""在本机 CPU 上运行双模型演示，上传原图只保留在内存中。"""

import argparse
import asyncio
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from io import BytesIO

import uvicorn
from PIL import Image
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from core.common import ROOT
from core.predictor import DEFAULT_RUNS, predict_both
from core.preprocessing import PROFILES

MAX_BYTES = 20 * 1024 * 1024
EXAMPLES = ROOT / 'demo/examples'
IMAGE_TYPES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def classify(data, runs, profile=None):
    try:
        with Image.open(BytesIO(data), formats=('JPEG', 'PNG', 'WEBP', 'BMP')) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError
            image.verify()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return {'error': '图片无法读取或尺寸过大，请换一张 JPG、PNG、WebP 或 BMP 图片。'}

    return predict_both(data, runs, profile=profile)


def build_demo(runs=DEFAULT_RUNS, profile=None):
    @asynccontextmanager
    async def lifespan(app):
        # Paddle 的初始化、缓存及后续推理保持在同一个线程。
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='zodiac') as worker:
            app.state.worker = worker
            yield

    async def upload(request):
        # 分块检查文件大小，超出上限时立即停止读取。
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_BYTES:
                return JSONResponse({'error': '请选择不超过 20 MB 的图片。'}, status_code=413)
            data.extend(chunk)

        result = await asyncio.get_running_loop().run_in_executor(
            request.app.state.worker, classify, bytes(data), runs, profile,
        )
        return JSONResponse(result, status_code=400 if 'error' in result else 200)

    async def samples(request):
        names = sorted(
            path.name
            for path in EXAMPLES.glob('*')
            if path.suffix.lower() in IMAGE_TYPES and path.is_file() and not path.is_symlink()
        )
        return JSONResponse(names)

    routes = [
        Route('/predict', upload, methods=['POST']),
        Route('/samples', samples),
    ]
    if EXAMPLES.is_dir():
        routes.append(Mount('/samples', app=StaticFiles(directory=EXAMPLES)))

    # 根路径放在最后，避免静态文件路由拦截预测和示例接口。
    routes.append(Mount('/', app=StaticFiles(directory=ROOT / 'demo/static', html=True)))
    return Starlette(lifespan=lifespan, routes=routes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resnet-dir', default=DEFAULT_RUNS['resnet50'])
    parser.add_argument('--vgg-dir', default=DEFAULT_RUNS['vgg16'])
    parser.add_argument('--input-profile', choices=PROFILES)
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--open', action='store_true', help='自动打开浏览器')
    args = parser.parse_args()

    runs = {'resnet50': args.resnet_dir, 'vgg16': args.vgg_dir}
    app = build_demo(runs, args.input_profile)
    config = uvicorn.Config(app, host='127.0.0.1', port=args.port)
    server = uvicorn.Server(config)

    with config.bind_socket() as sock:
        sock.listen()
        if args.open:
            webbrowser.open(f'http://127.0.0.1:{args.port}/')
        try:
            server.run(sockets=[sock])
        except KeyboardInterrupt:
            pass
