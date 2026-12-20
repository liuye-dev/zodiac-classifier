"""通用功能：项目路径、类别映射与实验配置校验。"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # 项目根目录。

# 标签以及对应中文。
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


def read_config(path, *, task):
    """
    读取实验配置，按任务类型校验配置项，并返回配置字典。
    任务类型有：训练、评估、预测。
    """
    cfg = read_json(path)

    if not isinstance(cfg, dict):
        raise ValueError(f"配置文件必须为 JSON：{path}")
    if task not in ("train", "evaluate", "predict"):
        raise ValueError(f"未知任务：{task}")

    # 对于不同任务，检查模型配置 JSON 文件中是否缺少必要的配置项。
    required = ["model", "image_size"]
    if task in ("evaluate", "train"):
        required += ["data_dir", "batch_size", "num_workers"]
    if task == "train":
        required += ["epochs", "learning_rate", "optimizer", "weight_decay"]
        required += ["pretrained", "device", "seed", "output_dir"]
        if cfg.get("optimizer") == "momentum":
            required.append("momentum")

    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"{path} 缺少配置项：{', '.join(missing)}")

    # 检查具体配置项是否符合要求。
    if cfg["model"] not in ("resnet50", "vgg16"):
        raise ValueError("配置项 model 必须为 resnet50 或 vgg16")
    if type(cfg["image_size"]) is not int or cfg["image_size"] != 224:
        raise ValueError("配置项 image_size 必须为 224")

    dropout = cfg.get("dropout_probability", 0.5)
    if type(dropout) not in (float, int) or not 0 <= dropout < 1:
        raise ValueError("配置项 dropout_probability 应在 [0, 1) 范围内")

    if task == "predict":
        return cfg

    if not isinstance(cfg["data_dir"], str) or not cfg["data_dir"].strip():
        raise ValueError("data_dir 必须是非空路径")

    for key, minimum in (("batch_size", 1), ("num_workers", 0)):
        if type(cfg[key]) is not int or cfg[key] < minimum:
            raise ValueError(f"{key} 必须为不小于 {minimum} 的整数")

    if task == "evaluate":
        return cfg

    # 只有训练会创建优化器和写入实验目录。
    if type(cfg["epochs"]) is not int or cfg["epochs"] < 1:
        raise ValueError("epochs 必须为不小于 1 的整数")
    if cfg["optimizer"] not in ("momentum", "adam"):
        raise ValueError("optimizer 必须为 momentum 或 adam")

    for key in ("learning_rate", "weight_decay", "momentum"):
        if key not in required:
            continue
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} 必须为非负有限数")
    if cfg["learning_rate"] == 0:
        raise ValueError("learning_rate 必须大于 0")

    if type(cfg["pretrained"]) is not bool or type(cfg["seed"]) is not int:
        raise ValueError("pretrained 必须为布尔值，seed 必须为整数")
    for key in ("device", "output_dir"):
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(f"{key} 必须是非空字符串")

    return cfg


def save_json(path, data):
    """将数据写入 JSON 文件，自动创建缺失的父目录。"""
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def check_run(run_dir, *, task="predict", expected_model=None):
    """校验模型类型、类别顺序和权重路径。"""
    directory = project_path(run_dir)
    cfg = read_config(directory / "config.json", task=task)
    if expected_model and cfg["model"] != expected_model:
        raise ValueError(
            f"所选目录需要 {expected_model}，实际配置为 {cfg['model']}：{directory}"
        )

    # 相同维度的分类层也可能使用不同的类别顺序。
    labels = directory / "labels.json"
    if labels.exists() and read_json(labels) != LABELS:
        raise ValueError(f"类别顺序与项目不一致，请核对 {labels}")

    weights = directory / "best.pdparams"
    if not weights.is_file() or not weights.stat().st_size:
        raise FileNotFoundError(
            f"缺少有效权重：{weights}，请放入与 config.json 同次训练的文件"
        )
    return cfg, weights
