"""项目路径、数据集常量与 JSON 文件读写。"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # 项目根目录。

SPLITS = ("train", "valid", "test")

# 标签顺序与分类层输出一一对应。
LABELS = [
    "ratt",
    "ox",
    "tiger",
    "rabbit",
    "dragon",
    "snake",
    "horse",
    "goat",
    "monkey",
    "rooster",
    "dog",
    "pig",
]
LABELS_CHINESE = [
    "鼠",
    "牛",
    "虎",
    "兔",
    "龙",
    "蛇",
    "马",
    "羊",
    "猴",
    "鸡",
    "狗",
    "猪",
]


def project_path(value):
    """稳定解析文件/目录的路径为绝对路径。"""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    else:
        return ROOT / path


def read_json(path):
    """读取 UTF-8 编码的 JSON 文件，返回解析后的 Python 对象。"""
    path = project_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到文件：{path}")
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, UnicodeError):
        raise ValueError(f"文件解析错误，请检查 JSON 格式和 UTF-8 编码：{path}")


def save_json(path, data):
    """将数据写入 JSON 文件，自动创建缺失的父目录。"""
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
