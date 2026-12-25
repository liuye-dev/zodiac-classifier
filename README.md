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

从 [权重网盘链接](https://pan.baidu.com/s/1qnQZQL5dPj60l7d3_RYgIQ?pwd=y969) 下载模型权重压缩包，提取码为 `y969`。将压缩包解压至项目根目录，确认两个权重文件位于以下位置。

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
├── README.md                    # 项目说明与运行步骤
├── requirements.txt             # Python 依赖
├── prepare_data.py              # 清洗原图并检查数据集
├── train.py                     # 训练、验证并保存最优权重
├── evaluate.py                  # 独立评估并导出逐图预测
├── plot_results.py              # 绘制实验图表
├── start-demo.sh                # 启动网页演示
├── core/
│   ├── common.py                # 路径、类别标签与 JSON 读写
│   ├── experiment.py            # 配置校验与实验目录管理
│   ├── dataset.py               # 图片索引、Dataset 和 DataLoader
│   ├── preprocessing.py         # 图片读取、增强与标准化
│   ├── model.py                 # 网络构建与权重加载
│   ├── training.py              # 优化器、学习率调度与单轮训练
│   ├── evaluating.py            # 验证与测试共用的指标计算和导出
│   └── predicting.py            # 双模型推理与模型缓存
├── demo/
│   ├── __main__.py              # python -m demo 入口
│   ├── app.py                   # 网页服务、上传校验和路由
│   ├── review.py                # 数据集抽样与图片访问
│   ├── static/                  # 识别页和抽查页的前端文件
│   └── examples/                # 演示图片
├── configs/
│   ├── resnet50-baseline.json   # ResNet50 基线配置
│   ├── vgg16-baseline.json      # VGG16 基线配置
│   └── experiments/             # 6 组 ResNet50 和 9 组 VGG16 实验配置
├── datasets/                    # 本地数据，不随仓库提供
│   ├── signs/                   # 原始数据集
│   └── signs_clean/             # 清洗后的数据集
├── outputs/
│   ├── README.md                # 实验记录说明
│   ├── experiment-summary.csv   # 实验结果汇总
│   ├── resnet50-02/             # 网页演示选用的 ResNet50 实验
│   │   ├── best.pdparams        # 从网盘下载的模型权重
│   │   └── evaluation-test/     # 测试指标与逐图预测
│   ├── vgg16-07/                # 网页演示选用的 VGG16 实验
│   │   ├── best.pdparams        # 从网盘下载的模型权重
│   │   └── evaluation-test/     # 测试指标与逐图预测
│   └── ...                      # 其余实验目录
└── docs/
    ├── figs/                    # 实验图表与网页截图
    └── pre-content.xlsx         # 答辩讲稿与配图
```

## 数据集说明

数据来自 elderyouth 在 Kaggle 发布的 [Chinese Zodiac Signs](https://www.kaggle.com/datasets/elderyouth/chinese-zodiac-signs)，共 12 类、8,507 张图片。

为方便复现实验，我们已将原始数据集和清洗后的数据集一并上传至 [数据集网盘链接](https://pan.baidu.com/s/1502LSORRR39G6EWr8RtUGg?pwd=6unf)，提取码为 `6unf`。

下载压缩包后解压至项目根目录，确保目录结构如下：

    datasets/
    ├── signs/          # 原始数据集（8,507 张）
    └── signs_clean/    # 清洗后的数据集（8,495 张）

使用网盘提供的数据集可直接进行模型训练、评估及数据集抽查，无需重复执行数据清洗。

若要重新开始，可按下方流程进行。

### 第一步：清洗原始数据（可选）

将下载的压缩包解压到 `datasets/signs/`，确保该目录直接包含 `train/`、`valid/` 和 `test/`。激活环境后，在项目根目录运行以下命令。

```sh
python -m prepare_data --clean
```

程序剔除损坏图片和标签冲突组，同类重复文件只保留一份。清洗结果写入新目录 `datasets/signs_clean/`。如果该目录已存在，直接执行第二步。

### 第二步：检查清洗结果（可选）

```sh
python -m prepare_data --check
```

程序只读检查目录和图片可读性，按类别统计三个集合的样本数量，并检查跨集合完全重复的文件。
