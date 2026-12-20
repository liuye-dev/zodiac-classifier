# 十二生肖图像分类系统

本项目基于 PaddlePaddle 框架，对使用 ImageNet 预训练的 ResNet50 和 VGG16 进行全参数微调。

输入一张图片后，两种模型分别给出前三个生肖候选及分数。

## 环境配置

本项目使用 `uv`  进行管理，在项目根目录执行下列命令：

```sh
uv venv --python 3.12
# macOS、Linux 使用：
source .venv/bin/activate
# Windows 使用：
.venv/Scripts/activate
uv pip install -r requirements.txt
```

当前默认使用 CPU 进行训练和推理。进行 GPU 实验时，按 [飞桨安装说明](https://www.paddlepaddle.org.cn/install/quick) 配置即可。

## 快速开始

```sh
bash ./start-demo.sh
```

## 目录结构

```text
zodiac-classifier/
├── prepare_data.py       # 数据检查与清洗
├── train.py              # 训练循环、逐轮验证与权重保存
├── evaluate.py           # 评估入口
├── predict.py            # 预测入口
├── start-demo.sh         # 网页启动
├── core/                 # PaddlePaddle 分类核心
│   ├── common.py         # 路径、配置和标签
│   ├── dataset.py        # 数据集与样本加载
│   ├── preprocessing.py  # 白底合成、增强与归一化
│   ├── engine.py         # 验证与测试循环
│   ├── metrics.py        # 分类指标与混淆矩阵
│   ├── predictor.py      # 权重加载、缓存与单图预测
│   └── models/           # 模型构建与分类层
│       ├── __init__.py   # 统一入口 build_model
│       ├── resnet50.py   # ResNet50
│       └── vgg16.py      # VGG16 与 Dropout 设置
├── demo/                 # 网页服务、static/ 静态资源和 examples/ 示例图
├── configs/              # 基线配置与 experiments/ 实验配置
├── datasets/             # signs/ 原图与 signs_clean/ 清洗数据
├── outputs/              # 本地训练权重、日志与评估结果
├── docs/                 # 数据、实验、演示与团队文档
└── requirements.txt      # 训练、推理、测试和网页演示依赖
```

## 数据集说明

本项目使用 Kaggle 的 [Chinese Zodiac Signs](https://www.kaggle.com/datasets/elderyouth/chinese-zodiac-signs)，共 12 类、8,507 张图片。

- 原始数据中有 3 张图片无法解码，另有 9 张完全重复的图片。

- 清洗后保留 **8,495 张**，其中训练集 7,185 张、验证集 650 张、测试集 660 张。

首次使用时，将下载的压缩包解压到 `datasets/signs/`，确保该目录直接包含 `train/`、`valid/` 和 `test/`。激活环境后，在项目根目录执行以下命令，程序会创建 `datasets/signs_clean/` 并检查跨集合重复。

```sh
python -m prepare_data --clean --source datasets/signs --check-duplicates
```

如果已有 `datasets/signs_clean/`，直接运行 `python -m prepare_data --check-duplicates` 复查即可。
