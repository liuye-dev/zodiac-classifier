# 十二生肖图像分类

使用 PaddlePaddle 微调 ResNet50 和 VGG16。输入一张图片后，两种模型分别给出前三个生肖候选及分数。

[Python 代码导读](docs/code-walkthrough.md) · [数据集指南](docs/data/dataset-guide.md) · [演示指南](docs/demo/demo-guide.md)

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
├── datasets/             # raw/ 原图与 signs_clean/ 清洗数据
├── outputs/              # 本地训练权重、日志与评估结果
├── docs/                 # 数据、实验、演示与团队文档
└── requirements.txt      # 训练、推理、测试和网页演示依赖
```

## 快速开始

在项目根目录执行下列命令。macOS 和 Linux 使用终端，Windows 使用 Git Bash。执行 Python 命令前先激活项目环境。

### 环境配置

安装 uv 后，在项目根目录执行一次。

```sh
uv venv --python 3.12
. .venv/bin/activate  # Windows Git Bash 使用 . .venv/Scripts/activate
uv pip install -r requirements.txt
```

默认使用 CPU。复现 GPU 实验时，按[飞桨安装说明](https://www.paddlepaddle.org.cn/install/quick)在对应环境中使用 GPU 版 Paddle，并检查配置中的 `device`。

### 数据准备

按[下载与清洗指南](docs/data/data-cleaning.md)将原始图片放入 `datasets/raw/`。若原图在 `datasets/signs/`，将 `--source` 改为该目录。已有 `datasets/signs_clean/` 时只执行第二条命令。

```sh
python -m prepare_data --clean --source datasets/raw --data-dir datasets/signs_clean
python -m prepare_data --check-duplicates
```

### 训练

选择一份基线配置。首次加载 ImageNet 权重需要联网。重跑时给每次实验指定独立的 `output_dir`。

```sh
python -m train --config configs/resnet50-baseline.json
python -m train --config configs/vgg16-baseline.json
```

训练在 `output_dir` 保存最佳权重 `best.pdparams`、逐轮指标 `history.csv`、最佳轮详情 `best-validation.json`、类别顺序 `labels.json` 和模型结构 `model.txt`。`config.json` 同时记录训练参数、实际读图方式和 Paddle 版本。

正式实验配置见 [ResNet50 记录](docs/experiments/resnet50/resnet50-experiments.md)和 [VGG16 记录](docs/experiments/vgg16/vgg16-experiments.md)。

### 测试与评估

将实验目录替换为实际生成的目录。评估程序读取 `config.json` 和 `best.pdparams`，将指标、混淆矩阵和逐图预测保存至 `evaluation-valid/` 或 `evaluation-test/`。

```sh
python -m evaluate --run-dir outputs/resnet50-baseline --split valid
python -m evaluate --run-dir outputs/resnet50-baseline --split test
```

两份基线配置、评估、预测和网页演示均对透明图片合成白底，原图保持不变。复现旧版评估时加 `--input-profile legacy-rgb-v1`，建议用 `--output-dir` 另存到新目录。见[双模型对照结果](outputs/README.md#白底处理对照)。

### 单图预测

```sh
python -m predict --run-dir outputs/resnet50-baseline --image "/path/to/image.jpg"
```

### 双模型演示

两种模型分别选用 ResNet50 第 02 组第 5 轮和 VGG16 第 07 组第 10 轮作为最佳权重。将每组配套的 `config.json` 和 `best.pdparams` 放入 `outputs/resnet50-02/` 和 `outputs/vgg16-07/`。演示无需完整训练集。示例图放在 `demo/examples/`，增删后刷新网页即可。同路径替换权重后请重启服务。

```sh
python -m predict --both --image demo/examples/03-tiger.jpg
./start-demo.sh
```

打开[本机演示页](http://127.0.0.1:7860/)，选择或拖入图片。按 Ctrl+C 关闭服务。模型路径和故障处理见[演示指南](docs/demo/demo-guide.md)。

### 数据集抽查

同一服务启动后，打开[数据集抽查页](http://127.0.0.1:7860/review.html)。页面从本机 `datasets/signs_clean/` 随机抽图，每个生肖一行三张。上下滚动浏览，点“换一组”可在当前位置重新抽图。默认使用训练集，也可切换到验证集或测试集。抽查无需模型权重，操作见[课堂抽查说明](docs/demo/demo-guide.md#课堂抽查)。
