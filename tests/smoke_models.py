"""用未训练的临时权重测试两种网络的存取与推理。结果不能用作准确率。"""
import gc
import tempfile
from pathlib import Path

import paddle
from PIL import Image

from predict import predict
from zodiac.common import LABELS, read_config, save_json
from zodiac.models import build_model


def smoke_test(name):
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        save_json(directory / 'config.json', read_config(f'configs/{name}-baseline.json'))
        save_json(directory / 'labels.json', LABELS)
        image = directory / '透明 测试图.png'
        Image.new('RGBA', (320, 280), (90, 128, 50, 150)).save(image)
        model = build_model(name, pretrained=False)
        head = model.fc if name == 'resnet50' else model.classifier[6]
        head.weight.set_value(paddle.zeros_like(head.weight))
        head.bias.set_value(paddle.arange(12, dtype='float32'))
        paddle.save(model.state_dict(), str(directory / 'best.pdparams'))
        del model, head
        gc.collect()
        profile = 'alpha-white-v1' if name == 'vgg16' else None
        results = predict(directory, image, profile=profile, expected_model=name)
        assert [r['label'] for r in results] == LABELS[:-4:-1], results
        assert 0.632 < results[0]['score'] < 0.633, results
        print(name, '临时权重测试通过', flush=True)


if __name__ == '__main__':
    paddle.set_device('cpu')
    for name in ('resnet50', 'vgg16'):
        smoke_test(name)
