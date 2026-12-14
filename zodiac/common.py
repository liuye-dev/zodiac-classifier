import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['ratt', 'ox', 'tiger', 'rabbit', 'dragon', 'snake',
          'horse', 'goat', 'monkey', 'rooster', 'dog', 'pig']
CHINESE = ['鼠', '牛', '虎', '兔', '龙', '蛇', '马', '羊', '猴', '鸡', '狗', '猪']


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def read_json(path):
    path = project_path(path)
    if not path.is_file():
        raise FileNotFoundError(f'找不到文件：{path}')
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f'请检查 JSON 格式和 UTF-8 编码：{path}（{exc}）') from exc


def read_config(path):
    cfg = read_json(path)
    if not isinstance(cfg, dict):
        raise ValueError(f'配置必须为 JSON 对象：{path}')
    required = ('model', 'epochs', 'batch_size', 'image_size', 'learning_rate',
                'num_workers', 'optimizer')
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f'{path} 缺少配置项：{", ".join(missing)}')
    if cfg['model'] not in ('resnet50', 'vgg16'):
        raise ValueError('model 必须为 resnet50 或 vgg16')
    for key in ('epochs', 'batch_size', 'num_workers'):
        minimum = 0 if key == 'num_workers' else 1
        if type(cfg[key]) is not int or cfg[key] < minimum:
            raise ValueError(f'{key} 必须为不小于 {minimum} 的整数')
    if type(cfg['image_size']) is not int or cfg['image_size'] != 224:
        raise ValueError('当前项目统一使用 224×224 输入')
    rate = cfg['learning_rate']
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
        raise ValueError('learning_rate 必须为有限正数')
    if cfg['optimizer'] not in ('momentum', 'adam'):
        raise ValueError('optimizer 必须为 momentum 或 adam')
    return cfg


def save_json(path, data):
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
