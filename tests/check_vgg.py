"""使用成员 4 的真实交接包验证三张样例，全程禁止该进程通过 Python 创建网络连接。"""
import hashlib
import json
import math
import sys
import time

from install_vgg import HANDOFF, MANIFEST_HASH, digest
from zodiac.common import ROOT, save_json


def block_network(event, args):
    if event == 'socket.connect':
        raise RuntimeError('离线验证期间禁止联网')


def main():
    sys.addaudithook(block_network)
    start = time.perf_counter()
    from predict import cached_model, check_run, predict

    raw = (ROOT / HANDOFF / 'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_HASH:
        raise ValueError('请重新校验交接包')
    manifest = json.loads(raw)
    run = ROOT / 'outputs/vgg16-07/training-output'
    for name, info in manifest['files'].items():
        if name != 'README.txt' and digest(ROOT / name) != info['sha256']:
            raise ValueError(f'交接文件校验失败：{name}')
    cfg, _, profile = check_run(run, 'vgg16')
    if profile != manifest['inference_input_profile'] or cfg['run_id'] != 'vgg16-07':
        raise ValueError('请检查实验编号和预处理方式')
    rows = []
    for sample in manifest['demo_images']:
        path = sample['image']
        result = predict(run, path, expected_model='vgg16')
        elapsed = time.perf_counter() - start
        top = result[0]
        if (top['label'] != sample['expected_prediction'] or
                not math.isclose(top['score'], sample['reference_score'], abs_tol=1e-5)):
            raise ValueError(f'{path} 与交接预期不符：{result}')
        print(f"{path} {top['chinese']} {top['score']:.6%} {elapsed:.3f}s", flush=True)
        rows.append(dict(image=path, seconds=elapsed, candidates=result))
        start = time.perf_counter()
    print(cached_model.cache_info())
    save_json(run.parent / 'member6-samples.json', rows)


if __name__ == '__main__':
    main()
