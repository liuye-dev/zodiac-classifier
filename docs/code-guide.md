# 代码导读

第一次读代码，先打开 [train.py](../train.py) 底部的 `main()`，再进入 `train()`。沿着“图片怎样变成输入、模型怎样学习、哪一轮权重被保存”三个问题往下读，最后看评估和演示怎样复用这份权重。

## 一、从入口看整个项目

根目录的四个 Python 文件都能独立运行。各阶段通过磁盘上的数据集、实验配置和权重衔接。下图的箭头表示数据流，程序之间的函数调用见后文。

```text
原始图片 → prepare_data.py → datasets/signs_clean/
                                ├── train/ 和 valid/ → train.py → 实验配置与最佳权重
                                └── test/            → evaluate.py 的测试数据

实验配置与最佳权重（outputs/实验编号/）
    ├── 配合测试集   → evaluate.py → 测试指标、混淆矩阵和逐图结果
    ├── 配合本地图片 → predict.py  → 命令行输出前三名
    └── 配合上传图片 → demo/app.py → 网页展示两种模型的前三名
```

| 你想弄清的问题 | 从哪个文件开始 | 接着看哪里 |
| --- | --- | --- |
| 一张图片属于哪个生肖 | [prepare_data.py](../prepare_data.py) | [core/common.py](../core/common.py) 的 `LABELS` 和 [core/dataset.py](../core/dataset.py) 的 `scan_split()` |
| 图片如何变成网络输入 | [core/dataset.py](../core/dataset.py) | [core/preprocessing.py](../core/preprocessing.py) |
| 两个网络在哪里切换 | [core/models/__init__.py](../core/models/__init__.py) | [resnet50.py](../core/models/resnet50.py) 和 [vgg16.py](../core/models/vgg16.py) |
| 哪些代码改变权重 | [train.py](../train.py) | `build_optimizer()` 和 `train_one_epoch()` |
| 准确率和 F1 如何计算 | [evaluate.py](../evaluate.py) | [core/engine.py](../core/engine.py) 和 [core/metrics.py](../core/metrics.py) |
| 一张新图片如何得到前三名 | [predict.py](../predict.py) 或 [demo/app.py](../demo/app.py) | [core/predictor.py](../core/predictor.py) |

[core/__init__.py](../core/__init__.py) 和 [demo/__init__.py](../demo/__init__.py) 只包含包说明。模型子包的 `__init__.py` 还定义了实际参与运行的 `build_model()`。

## 二、从文件夹到一批训练图片

### prepare_data.py 如何清洗原图

执行 `python -m prepare_data --clean --source datasets/signs` 时，`main()` 调用 `clean_data()`。默认目标是 `datasets/signs_clean/`。如果目标已存在，程序会停止，避免覆盖已有数据。

1. `scan_split()` 按目录收集图片路径和类别编号。`load_rgb()` 检查图片能否解码。
2. 对原始文件字节计算 SHA-256。相同内容对应多个类别时，排除整组。相同内容、相同类别时，按测试集、验证集、训练集的优先顺序保留一份，避免训练时见到测试图片。
3. 优先用硬链接保留文件，无法创建硬链接时再复制。白底合成和缩放都在读取时进行，不会把处理后的像素写回数据集。

这一步只能识别字节完全相同的文件。重新压缩、裁剪过的相似图片可能保留下来。当前数据划分为训练集 7,185 张、验证集 650 张、测试集 660 张，详见[数据集说明](data/dataset-guide.md)。

### core/dataset.py 如何生成标签

以 `datasets/signs_clean/train/dog/` 下的一张图片为例。[core/common.py](../core/common.py) 中的 `LABELS` 按固定顺序排列，编号从 0 开始。狗对应 `LABELS[10] == 'dog'`，中文名称为 `CHINESE[10] == '狗'`。训练标签、输出层第 11 个分数和网页上的“狗”都使用这个编号。

`ZodiacDataset.__init__()` 保存路径和标签。`DataLoader` 取样时才调用 `__getitem__()`，依次执行 `load_rgb()` 和 `build_transform()` 返回的变换，最后交给模型一批图片和标签。

| 阶段 | 单张图片的处理 | 目的 |
| --- | --- | --- |
| 训练 | 随机裁剪缩放、随机水平翻转、颜色扰动 | 同一张图片在不同轮次可以呈现不同外观 |
| 验证、测试、预测 | `Resize(256)` 后中心裁剪到 224 × 224 | 在固定的输入条件下比较模型 |
| 所有阶段 | 转为张量，按 ImageNet 的通道均值和标准差归一化 | 与预训练网络的输入约定一致 |

[core/preprocessing.py](../core/preprocessing.py) 还决定透明图片如何读取。训练和轮内验证遵循配置的 `input_profile`。两份基线配置使用白底，缺少该字段的历史配置按直接转 RGB 处理。独立评估和预测默认使用白底，复现旧读图方式时可加 `--input-profile legacy-rgb-v1`。

## 三、沿 train.py 读完一次训练

### 第一步，读取实验配置

`main()` 调用 `read_config(..., task='train')` 校验参数，再把配置字典传给 `train(cfg)`。以 [ResNet50 基线配置](../configs/resnet50-baseline.json) 为例，程序使用 CPU，批大小为 16，共训练 5 轮。这里的基线参数与[正式实验第 02 组](../configs/experiments/resnet50-02.json)分开记录。

`train()` 设置设备和随机种子，创建独立输出目录，分别构建训练和验证加载器。训练集会打乱顺序，验证集保持固定顺序。测试集在这个阶段不会被加载。

### 第二步，构建十二分类网络

`from core.models import build_model` 导入的是 [core/models/__init__.py](../core/models/__init__.py) 中的函数。它根据 `cfg['model']` 选择网络。启用 `pretrained` 时，先加载原始 ImageNet 网络权重，再新建十二分类输出层。

| 网络 | 项目中的修改 | 最后一层的输入与输出 |
| --- | --- | --- |
| [ResNet50](../core/models/resnet50.py) | 替换 `model.fc`，保留残差网络提取的特征 | 2,048 维特征 → 12 个分数 |
| [VGG16](../core/models/vgg16.py) | 替换 `model.classifier[6]`，按配置调整两处 Dropout | 4,096 维特征 → 12 个分数 |

网络主体由 PaddlePaddle 提供，本项目的两个模型文件负责适配分类任务。查看完整层次结构时，打开对应实验生成的 `model.txt`。优化器接收 `model.parameters()`，主干网络和新分类层一起参与微调。

### 第三步，跟踪一个批次的参数更新

打开 [train.py](../train.py) 的 `train_one_epoch()`。假设当前是一个完整的 16 张图片的批次。

```text
images  [16, 3, 224, 224]   批大小、RGB 通道、高、宽
   │ model(images)
   ▼
logits  [16, 12]            每张图片对应 12 个原始分数
   │ cross_entropy(logits, labels.reshape([-1]))，标签形状为 [16]
   ▼
loss    标量                 当前批次的平均交叉熵
```

| 关键语句 | 执行后发生了什么 |
| --- | --- |
| `model.train()` | 恢复训练模式，使 Dropout 和 BatchNorm 按训练规则工作 |
| `logits = model(images)` | 前向传播得到各类别的原始分数。交叉熵内部处理 softmax |
| `loss.backward()` | 反向传播，计算损失对各可训练参数的梯度 |
| `optimizer.step()` | Momentum 或 Adam 使用梯度和当前学习率更新参数 |
| `optimizer.clear_grad()` | 清除当前批次的梯度，避免下一批继续累加 |

每一批都更新一次参数。最后一批可能不足 16 张，因此整轮损失按“各批平均损失乘以实际批大小，求和后除以样本总数”计算。

### 第四步，验证并保存最佳轮次

`train_one_epoch()` 返回后，`train()` 调用 [core/engine.py](../core/engine.py) 的 `evaluate()`。其中 `model.eval()` 切换网络行为，`@paddle.no_grad()` 关闭梯度记录。验证结束后，下一轮开头的 `model.train()` 会恢复训练模式。

每轮写入 `history.csv`。只有验证准确率严格高于此前最高值时，才同时更新 `best.pdparams` 和 `best-validation.json`。两轮准确率相同会保留较早的一轮。最后运行 `schedule.step()` 推进余弦退火学习率，因此 CSV 记录的是本轮实际使用的学习率。

**一个容易混淆的地方**是 `optimizer.step()` 每批执行一次，`schedule.step()` 每轮执行一次。即使训练轮数相同，增大批大小也会减少参数更新次数。

## 四、从训练文件到独立评估

[训练输出说明](../outputs/README.md)记录了各组实验的实际文件和缺项。新训练按下表保存结果。

| 文件 | 后续用途 |
| --- | --- |
| `config.json` | 重建网络、确定输入尺寸、核对训练时的预处理方式 |
| `labels.json` | 检查模型输出编号与项目类别顺序是否一致 |
| `model.txt` | 查看网络结构和分类层 |
| `history.csv` | 画训练损失、验证损失、验证准确率与学习率曲线 |
| `best-validation.json` | 查找最佳轮次和该轮验证指标 |
| `best.pdparams` | 加载所选轮次的网络参数，用于评估和预测 |

[evaluate.py](../evaluate.py) 是独立的命令行入口。[core/engine.py](../core/engine.py) 中的 `evaluate()` 同时供它和训练程序调用。两条路径的区别在于模型的来源。

- **训练期间**直接把当前内存中的模型交给 `evaluate()`，依据验证集结果选择权重。
- **独立评估**先用 [core/predictor.py](../core/predictor.py) 的 `check_run()` 核对实验目录，再用 `load_model()` 重建网络并加载最佳权重，按 `--split` 选择验证集或测试集。

[core/metrics.py](../core/metrics.py) 的 `classification_metrics()` 根据整个评估集的真实标签和预测标签构建混淆矩阵。行是真实类别，列是预测类别。假如一张狗图被判成虎，就给第 10 号行、第 2 号列加 1，编号从 0 开始。

- **Accuracy** 等于对角线之和除以总样本数。
- **Precision** 回答“预测为狗的图片中，多少真的是狗”，分母是狗这一列的总数。
- **Recall** 回答“所有狗图中，多少被认出来”，分母是狗这一行的总数。
- **Macro-F1** 先分别计算 12 个类别的 F1，再取算术平均，每类权重相同。

`save_metrics()` 导出 `metrics.json`、`per_class.csv` 和 `confusion_matrix.csv`。`evaluate.py` 另外写入记录权重摘要和读图方式的 `input-preprocessing.json`，以及逐图结果 `predictions.csv`。要分析某个误判，可以先查混淆矩阵，再按真实和预测类别筛选 CSV 找到原图。

## 五、从一张新图片到网页前三名

命令行和网页最终都进入 [core/predictor.py](../core/predictor.py)。

```text
python -m predict --run-dir …  → predict.py → predict()
python -m predict --both …     → predict.py → predict_both()
python -m demo --open          → demo/__main__.py → demo/app.py
                                收到 POST /predict 后
                                upload() → classify() → predict_both()
```

1. [predict.py](../predict.py) 接收本地图片路径。[demo/__main__.py](../demo/__main__.py) 启动 [demo/app.py](../demo/app.py)，网页上传时先检查文件大小、格式和像素数，再把图片字节交给预测模块。
2. `check_run()` 校验实验目录。`prepare_input()` 选定设备、读取图片、执行固定变换，再通过 `unsqueeze(0)` 添加批次维度，得到 `[1, 3, 224, 224]`。
3. `predict_both()` 让两个模型共用这份输入，各自独立打分。一个模型加载失败时，另一个仍可返回结果。网页使用 `cached_model()` 复用已加载的模型，同一路径更换权重后需重启服务。
4. `top_three()` 对 12 个分数做 softmax，按分数从高到低选出三个类别。[网页](../demo/static/index.html) 将分数显示为百分数。单张图片的最高分不能代替整个测试集的准确率。

## 六、按现有文件选择运行路线

先按[快速开始](../README.md)配置并激活环境，在项目根目录执行。下列两条路线可以独立使用。

### 使用已有权重

按[演示指南](demo/demo-guide.md)放好两份本地权重和配置即可预测。测试命令另需完整的 `datasets/signs_clean/test/`。

```bash
python -m predict --both --image demo/examples/03-tiger.jpg
python -m evaluate --run-dir outputs/resnet50-02 --split test
python -m evaluate --run-dir outputs/vgg16-07 --split test
python -m demo --open
```

### 从数据开始训练一组基线

仅在尚未生成清洗目录时执行第一条命令。已有清洗数据时直接从检查重复图片开始。训练输出目录需要为空，首次下载 ImageNet 权重需要联网。

```bash
python -m prepare_data --clean --source datasets/signs
python -m prepare_data --check-duplicates
python -m train --config configs/resnet50-baseline.json
python -m evaluate --run-dir outputs/resnet50-baseline --split test
python -m predict --run-dir outputs/resnet50-baseline --image demo/examples/03-tiger.jpg
```

换用 [VGG16 基线](../configs/vgg16-baseline.json) 时，后两条命令的实验目录也要换成 `outputs/vgg16-baseline`。`--both` 默认读取正式实验的两个目录，单独检查新训练的权重请使用 `--run-dir`。
