import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['ratt', 'ox', 'tiger', 'rabbit', 'dragon', 'snake',
          'horse', 'goat', 'monkey', 'rooster', 'dog', 'pig']
CHINESE = ['鼠', '牛', '虎', '兔', '龙', '蛇', '马', '羊', '猴', '鸡', '狗', '猪']


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def read_config(path):
    with project_path(path).open(encoding='utf-8') as f:
        cfg = json.load(f)
    if cfg['model'] not in ('resnet18', 'resnet50', 'vgg16'):
        raise ValueError('model 必须为 resnet18、resnet50 或 vgg16')
    for key in ('epochs', 'batch_size'):
        if cfg[key] <= 0:
            raise ValueError(f'{key} 必须大于 0')
    if cfg['image_size'] != 224:
        raise ValueError('当前项目统一使用 224×224 输入')
    if cfg['learning_rate'] <= 0 or cfg['num_workers'] < 0:
        raise ValueError('学习率必须为正，num_workers 不得为负')
    if cfg['optimizer'] not in ('momentum', 'adam'):
        raise ValueError('optimizer 必须为 momentum 或 adam')
    return cfg


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
