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
├── docs/figs/            # 六张实验图
└── requirements.txt      # 项目依赖
```

### 代码阅读顺序

1. **数据准备**。从 `prepare_data.py` 的 `main()` 进入清洗或检查流程。两者都通过 `group_images()` 收集样本，图片索引和解码分别由 `dataset.py`、`preprocessing.py` 提供。
2. **训练与验证**。先读 `train.py` 的 `train()`。每轮先调用 `training.py` 的 `train_one_epoch()` 更新参数，再调用 `evaluation.py` 的 `evaluate()` 评估验证集。验证准确率提高时保存 `best.pdparams`。
3. **独立评估**。`evaluate.py` 从实验目录读取配置和最佳权重，复用同一个 `evaluate()`，默认评估测试集。训练与独立评估共用 `build_loader()` 和 `load_model()`。
4. **网页预测**。`demo/app.py` 校验上传的图片，调用 `predictor.py` 的 `predict_both()`。两个模型共用一份输入，分别返回前三个候选。数据集抽查由 `demo/review.py` 单独处理。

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


## 实验评估与制图

[实验记录](outputs/README.md) 包含两种网络的 15 组实验。已有训练记录和测试指标时，直接运行 `python -m plot_results` 即可生成六张图，保存在 `docs/figs/`。

如需重新评估，先在对应目录放入两份最佳权重。以下命令会更新测试结果和图片。

```sh
python -m evaluate --run-dir outputs/resnet50-02 --split test
python -m evaluate --run-dir outputs/vgg16-07 --split test
python -m plot_results
```
