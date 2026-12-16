"""离线检查两份正式权重，核对同一原图的文件和内存输入。"""
import sys
import time

from install_resnet import WEIGHT_SHA256
from install_vgg import digest
from tests.check_vgg import block_network
from zodiac.common import ROOT, save_json


def main():
    sys.addaudithook(block_network)
    from predict import DEFAULT_RUNS, check_run, predict_both

    expected = {
        'resnet50': ('legacy-rgb-v1', WEIGHT_SHA256),
        'vgg16': ('alpha-white-v1', '029e1a78e27efc75249268912e525138a77beac8328de529a290fc5e77ef8991'),
    }
    for name, (directory, profile) in DEFAULT_RUNS.items():
        _, weights, active = check_run(directory, name, profile)
        if (active, digest(weights)) != expected[name]:
            raise ValueError(f'{name} 预处理或权重与交接不符')
    rows = []
    for sample, label in [('01-ratt.jpg', 'ratt'), ('02-ox.jpg', 'ox'), ('03-tiger.jpg', 'tiger')]:
        image = 'demo-images/' + sample
        start = time.perf_counter()
        result = predict_both(image)
        elapsed = time.perf_counter() - start
        if result != predict_both((ROOT / image).read_bytes()):
            raise ValueError(f'{image} 文件与内存输入结果不一致')
        for name in expected:
            scores = result[name].get('candidates', [])
            if len(scores) != 3 or scores[0]['label'] != label:
                raise ValueError(f'{image} {name} 与预期不符：{result[name]}')
            print(f"{image} {name} {scores[0]['chinese']} {scores[0]['score']:.6%}", flush=True)
        rows.append(dict(image=image, seconds=elapsed, **result))
    save_json('outputs/member6/dual-samples.json', rows)


if __name__ == '__main__':
    main()
