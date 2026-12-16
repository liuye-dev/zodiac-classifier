"""项目路径、类别映射与实验配置校验。"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 目录名、模型输出和中文名称按相同下标对应。ratt 沿用原始数据集的拼写。
LABELS = [
    'ratt', 'ox', 'tiger', 'rabbit', 'dragon', 'snake',
    'horse', 'goat', 'monkey', 'rooster', 'dog', 'pig',
]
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


def read_config(path, *, task):
    """按任务校验所需字段，单图预测只需要模型和输入相关配置。"""
    cfg = read_json(path)
    if not isinstance(cfg, dict):
        raise ValueError(f'配置必须为 JSON 对象：{path}')
    if task not in ('train', 'evaluate', 'predict'):
        raise ValueError(f'未知任务：{task}')

    required = ['model', 'image_size']
    if task != 'predict':
        required.extend(['data_dir', 'batch_size', 'num_workers'])
    if task == 'train':
        required.extend([
            'epochs', 'learning_rate', 'optimizer', 'weight_decay',
            'pretrained', 'device', 'seed', 'output_dir',
        ])
        if cfg.get('optimizer') == 'momentum':
            required.append('momentum')

    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f'{path} 缺少配置项：{", ".join(missing)}')

    if cfg['model'] not in ('resnet50', 'vgg16'):
        raise ValueError('model 必须为 resnet50 或 vgg16')
    if type(cfg['image_size']) is not int or cfg['image_size'] != 224:
        raise ValueError('当前项目统一使用 224×224 输入')

    dropout = cfg.get('dropout_probability', 0.5)
    if type(dropout) not in (float, int) or not 0 <= dropout < 1:
        raise ValueError('dropout_probability 应在 [0, 1) 范围内')

    if task == 'predict':
        return cfg

    if not isinstance(cfg['data_dir'], str) or not cfg['data_dir'].strip():
        raise ValueError('data_dir 必须是非空路径')
    for key in ('batch_size', 'num_workers', 'epochs'):
        if key not in required:
            continue
        minimum = 0 if key == 'num_workers' else 1
        if type(cfg[key]) is not int or cfg[key] < minimum:
            raise ValueError(f'{key} 必须为不小于 {minimum} 的整数')

    if task == 'evaluate':
        return cfg

    # 只有训练会创建优化器和写入实验目录。
    if cfg['optimizer'] not in ('momentum', 'adam'):
        raise ValueError('optimizer 必须为 momentum 或 adam')
    for key in ('learning_rate', 'weight_decay', 'momentum'):
        if key not in required:
            continue
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{key} 必须为非负有限数')
    if cfg['learning_rate'] == 0:
        raise ValueError('learning_rate 必须大于 0')

    if type(cfg['pretrained']) is not bool or type(cfg['seed']) is not int:
        raise ValueError('pretrained 必须为布尔值，seed 必须为整数')
    for key in ('device', 'output_dir'):
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(f'{key} 必须是非空字符串')

    return cfg


def save_json(path, data):
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
