"""在本机 CPU 上运行双模型演示，上传原图只保留在内存中。"""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from io import BytesIO
import webbrowser

import uvicorn
from PIL import Image
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from predict import DEFAULT_RUNS, PROFILES, RESNET_FINAL, VGG_FINAL, predict_both
from zodiac.common import ROOT

MAX_BYTES = 20 * 1024 * 1024
SAMPLES = ['01-ratt.jpg', '02-ox.jpg', '03-tiger.jpg']


def classify(data, runs):
    try:
        with Image.open(BytesIO(data), formats=('JPEG', 'PNG', 'WEBP', 'BMP')) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError
            image.verify()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return {'error': '图片无法读取或尺寸过大，请换一张 JPG、PNG、WebP 或 BMP 图片。'}
    return predict_both(data, runs)


def build_demo(runs=DEFAULT_RUNS):
    @asynccontextmanager
    async def lifespan(app):
        # Paddle 的初始化、缓存及后续推理保持在同一个线程。
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='zodiac') as worker:
            app.state.worker = worker
            yield

    async def upload(request):
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_BYTES:
                return JSONResponse({'error': '请选择不超过 20 MB 的图片。'}, status_code=413)
            data.extend(chunk)
        result = await asyncio.get_running_loop().run_in_executor(
            request.app.state.worker, classify, bytes(data), runs)
        return JSONResponse(result, status_code=400 if 'error' in result else 200)

    async def page(request):
        return FileResponse(ROOT / 'demo.html')

    async def css(request):
        return FileResponse(ROOT / 'demo.css', media_type='text/css')

    async def samples(request):
        return JSONResponse([name for name in SAMPLES if (ROOT / 'demo-images' / name).is_file()])

    async def sample(request):
        name = request.path_params['name']
        path = ROOT / 'demo-images' / name
        if name not in SAMPLES or not path.is_file():
            return JSONResponse({'error': '找不到示例图片。'}, status_code=404)
        return FileResponse(path, media_type='image/jpeg')

    return Starlette(lifespan=lifespan, routes=[
        Route('/', page), Route('/demo.css', css), Route('/samples', samples),
        Route('/samples/{name}', sample), Route('/predict', upload, methods=['POST']),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resnet-dir', default=RESNET_FINAL)
    parser.add_argument('--vgg-dir', default=VGG_FINAL)
    parser.add_argument('--vgg-profile', choices=PROFILES)
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--open', action='store_true', help='自动打开浏览器')
    args = parser.parse_args()
    runs = {'resnet50': (args.resnet_dir, None), 'vgg16': (args.vgg_dir, args.vgg_profile)}
    app = build_demo(runs)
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


if __name__ == '__main__':
    main()
