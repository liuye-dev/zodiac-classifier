"""在本机启动十二生肖识别界面。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from html import escape
import os

from predict import PROFILES, check_run, predict
from zodiac.common import ROOT

os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
os.environ['HF_HUB_OFFLINE'] = '1'
# Gradio 启动时会访问自己的本机地址，避免系统代理拦截该请求。
os.environ['NO_PROXY'] = ','.join(filter(None, [os.getenv('NO_PROXY'), '127.0.0.1', 'localhost']))

NAMES = {'resnet50': 'ResNet50', 'vgg16': 'VGG16'}
VGG_FINAL = 'outputs/vgg16-07/training-output'


def sample_images():
    images = ROOT / 'demo-images'
    examples = [images / name for name in ('01-ratt.jpg', '02-ox.jpg', '03-tiger.jpg')]
    if all(path.is_file() for path in examples):
        return '验证集示例 · 成员 4', [str(path) for path in examples]
    test = ROOT / 'datasets/signs_clean/test'
    paths = [test / label / '00000004.jpg' for label in ('tiger', 'rabbit', 'horse', 'dog')]
    return '测试集示例', [str(path) for path in paths if path.is_file()]


def render_scores(name, scores):
    rows = []
    for item in scores:
        percent = f"{item['score']:.2%}"
        display = '&lt;0.01%' if 0 < item['score'] < 0.00005 else percent
        rows.append(f"""<div class="score"><b>{item['chinese']}</b>
            <div class="track"><div style="width:{percent}"></div></div>
            <span>{display}</span></div>""")
    return f'<section class="scores"><h3>{NAMES[name]}</h3>{"".join(rows)}</section>'


def results(runs, choice, image=None):
    sections = []
    for name in (runs if choice == 'both' else [choice]):
        directory, profile = runs[name]
        try:
            if image is None:
                check_run(directory, name, profile)
                sections.append(f'<p class="ready">{NAMES[name]} · 模型文件已就位，点击开始识别。</p>')
            else:
                scores = predict(directory, image, profile=profile, expected_model=name)
                sections.append(render_scores(name, scores))
        except FileNotFoundError as exc:
            if (ROOT / directory / 'config.json').is_file() and (ROOT / directory / 'best.pdparams').is_file():
                sections.append(f'<div class="notice">{escape(str(exc))}</div>')
            else:
                sections.append(f'<div class="notice"><b>{NAMES[name]} · 等待模型文件</b>'
                                f'<p>请将同一次实验的 config.json 和 best.pdparams 放入 '
                                f'<code>{escape(str(directory))}</code>，然后重新识别。</p></div>')
        except (OSError, ValueError, RuntimeError) as exc:
            sections.append(f'<div class="notice"><b>{NAMES[name]} 暂不可用</b>'
                            f'<p>{escape(str(exc))}</p></div>')
    return ''.join(sections)


def build_demo(runs):
    import gradio as gr

    # Gradio 会轮换工作线程。让 Paddle 初始化和缓存模型的推理始终在同一线程执行。
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='zodiac-inference')

    def classify(image, choice):
        if not image:
            return '<div class="notice">请先上传图片或选择示例。</div>'
        return worker.submit(results, runs, choice, image).result()

    sample_label, samples = sample_images()
    default = 'resnet50'
    if not (ROOT / runs[default][0] / 'best.pdparams').is_file():
        if (ROOT / runs['vgg16'][0] / 'best.pdparams').is_file():
            default = 'vgg16'
    with gr.Blocks(title='十二生肖识别', analytics_enabled=False, delete_cache=(3600, 86400)) as app:
        gr.HTML("""<header id="titlebar"><div class="seal">十二<br>生肖</div>
            <div><h1>十二生肖识别</h1><p>上传一张图片，查看模型预测的前三个生肖。</p></div>
            <small>PaddlePaddle　/　本地 CPU</small></header>""")
        with gr.Row(elem_id='workbench'):
            with gr.Column(scale=6, min_width=300, elem_id='input-panel'):
                with gr.Row(equal_height=True, elem_id='imagehead'):
                    gr.HTML('<h2><i>01</i> 选择图片</h2>')
                    upload = gr.UploadButton('上传图片', file_types=['.jpg', '.jpeg', '.png', '.webp', '.bmp'],
                                             size='sm', min_width=100, scale=0, elem_id='upload')
                image = gr.Image(value=samples[0] if samples else None, type='filepath', image_mode=None,
                                 sources=['upload'], interactive=True, height=300, buttons=[],
                                 placeholder='拖放图片，或点击上传', show_label=False,
                                 container=False, elem_id='photo')
                upload.upload(lambda file: str(file), upload, image, api_visibility='private')
                if samples:
                    gr.Examples(samples, inputs=image, label=sample_label, elem_id='samples',
                                cache_examples=False, api_visibility='private')
            with gr.Column(scale=5, min_width=300, elem_id='output-panel'):
                gr.HTML('<h2><i>02</i> 选择模型</h2>')
                model = gr.Radio([(v, k) for k, v in NAMES.items()] + [('双模型对比', 'both')],
                                 value=default, show_label=False, container=False, elem_id='models')
                run = gr.Button('开始识别', variant='primary', elem_id='run')
                gr.HTML('<h2 class="result-title"><i>03</i> 识别结果</h2>')
                output = gr.HTML(results(runs, default), elem_id='scores')
                gr.HTML('<p class="hint">模型只区分十二生肖。即使图片中没有生肖动物，也会给出候选结果。</p>')
        run.click(classify, [image, model], output, api_visibility='private', concurrency_limit=1)
        gr.on([image.change, model.change], lambda choice: results(runs, choice),
              model, output, api_visibility='private', queue=False)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resnet-dir', default='outputs/resnet50-baseline')
    parser.add_argument('--vgg-dir', default=VGG_FINAL)
    parser.add_argument('--vgg-profile', choices=PROFILES)
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--open', action='store_true', help='自动打开浏览器')
    args = parser.parse_args()
    runs = {'resnet50': (args.resnet_dir, None), 'vgg16': (args.vgg_dir, args.vgg_profile)}
    app = build_demo(runs)
    import gradio as gr
    theme = gr.themes.Base(font=['Microsoft YaHei', 'system-ui', 'sans-serif'], primary_hue='red')
    app.launch(server_name='127.0.0.1', server_port=args.port, share=False, inbrowser=args.open,
               theme=theme, css_paths=ROOT / 'demo.css', footer_links=[], enable_monitoring=False,
               ssr_mode=False, max_file_size='20mb')


if __name__ == '__main__':
    main()
