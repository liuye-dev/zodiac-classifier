# 十二生肖图像分类系统

本项目基于 PaddlePaddle 框架，对使用 ImageNet 预训练的 ResNet50 和 VGG16 进行全参数微调。

输入一张图片后，两种模型分别给出前三个生肖候选及分数。

## 环境配置

本项目使用 `uv` 进行管理，在项目根目录执行下列命令：

```sh
uv venv --python 3.12
# macOS、Linux 使用：
source .venv/bin/activate
# Windows 使用：
.venv/Scripts/activate
uv pip install -r requirements.txt
```

当前默认使用 CPU 进行训练和推理。进行 GPU 实验时，按 [飞桨安装说明](https://www.paddlepaddle.org.cn/install/quick) 配置即可。

## 模型配置

从 [网盘链接](https://pan.baidu.com/s/1qnQZQL5dPj60l7d3_RYgIQ?pwd=y969) 下载模型权重压缩包，提取码为 `y969`。将压缩包解压至项目根目录，确认两个权重文件位于以下位置。

```text
outputs/
├── resnet50-02/
│   └── best.pdparams
└── vgg16-07/
    └── best.pdparams
```

配置完成后即可运行，无需重新训练模型。

## 快速开始

```sh
bash ./start-demo.sh
```

## 目录结构

```text
zodiac-classifier/
├── prepare_data.py       # 清洗原图、检查数据集
├── plot_results.py       # 从实验输出生成对比图
├── train.py              # 组织训练、验证、记录指标和保存最佳权重
├── evaluate.py           # 加载已训练模型，独立评估并导出结果
├── start-demo.sh         # 启动网页演示
├── core/
│   ├── common.py         # 项目路径、标签、数据集划分名称和 JSON 读写
│   ├── experiment.py     # 校验配置、创建实验目录、检查已有实验
│   ├── dataset.py        # 图片索引、Dataset 和 DataLoader
│   ├── preprocessing.py  # 图片读取、增强与按通道标准化
│   ├── models.py         # 网络结构与权重加载
│   ├── training.py       # 优化器、学习率调度器和单轮训练
│   ├── evaluation.py     # 验证与测试共用的评估循环、指标计算与保存
│   └── predictor.py      # 单图双模型预测与缓存
├── demo/
│   ├── __main__.py       # python -m demo 入口
│   ├── app.py            # 网页服务、上传校验和路由
│   ├── review.py         # 数据集抽样与图片访问
│   ├── static/           # 网页静态资源
│   └── examples/         # 演示图片
├── configs/              # 基线配置与实验配置
├── datasets/             # signs/ 原图与 signs_clean/ 清洗数据
├── outputs/              # 各次实验的权重、训练记录与评估结果
├── docs/figs/            # 实验图表与网页截图
└── requirements.txt      # 项目依赖
```

## 数据集说明

数据来自 elderyouth 在 Kaggle 发布的 [Chinese Zodiac Signs](https://www.kaggle.com/datasets/elderyouth/chinese-zodiac-signs)，共 12 类、8,507 张图片。

### 第一步：清洗原始数据

将下载的压缩包解压到 `datasets/signs/`，确保该目录直接包含 `train/`、`valid/` 和 `test/`。激活环境后，在项目根目录运行以下命令。

```sh
python -m prepare_data --clean
```

程序剔除损坏图片和标签冲突组，同类重复文件只保留一份。清洗结果写入新目录 `datasets/signs_clean/`。如果该目录已存在，直接执行第二步。

### 第二步：检查清洗结果

```sh
python -m prepare_data --check
```

程序只读检查目录和图片可读性，按类别统计三个集合的样本数量，并检查跨集合完全重复的文件。
