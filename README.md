# 十二生肖分类

基于 PaddlePaddle 的十二生肖图像分类，使用 ResNet50 和 VGG16 两种经典卷积网络。

## 目录结构

```text
zodiac-classifier/
├── configs/              # 模型与训练配置
├── datasets/signs_clean/
│   ├── train/            # 训练集，各含 12 个类别目录
│   ├── valid/            # 验证集
│   └── test/             # 测试集
├── zodiac/               # 数据加载、模型与指标计算
├── tests/                # 配置、图片、临时权重测试
├── outputs/              # 训练生成的权重、日志和评估结果
├── prepare_data.py       # 数据检查与清洗
├── train.py              # 模型训练
├── evaluate.py           # 模型评估
├── predict.py            # 单图预测
├── demo.py / demo.html / demo.css  # 本机演示服务和页面
├── requirements-demo.txt # 界面及基础依赖
└── requirements.txt      # 命令行基础依赖
```

## 快速开始

以下命令均在项目根目录执行。

### 环境配置

使用 `uv` 配置环境:

```Shell
uv venv --python 3.12
# macOS
source .venv/bin/activate
# Windows
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

默认使用 CPU。使用 GPU 时，按[飞桨安装说明](https://www.paddlepaddle.org.cn/install/quick)安装对应 GPU 版本，并将训练配置的 `device` 改为 `gpu:0`。

### 本地双模型演示

从成员 3、4 获取原始交接包 `resnet50-for-member-6.zip` 和 `vgg16-model.zip`。仓库不含模型权重和演示样例包。以下命令在已激活的 Python 3.12 环境中运行，替换压缩包路径即可。

```bash
uv pip install -r requirements-demo.txt
python -m install_resnet "/path/to/resnet50-for-member-6.zip"
python -m install_vgg "/path/to/vgg16-model.zip"
python -m tests.check_both
python -m demo --open
```

已配置好的 Windows 电脑可直接双击 `start-demo.cmd`。在[本机演示页](http://127.0.0.1:7860/)选择图片、拖入文件或点击示例，自动显示 ResNet50-02 和 VGG16-07 各自的前三名及分数。两组结果独立显示，无置信度筛选。关闭服务时在终端按 Ctrl+C。

单图演示只用本地 CPU 和权重，无需训练集。默认目录为 `outputs/resnet50-02/` 和 `outputs/vgg16-07/training-output/`。详情见[演示指南](docs/demo-guide.md)、[双模型复核记录](docs/dual-integration.md)和[成员 6 答辩稿](docs/member-6-presentation.md)。

### 数据检查与清洗

图片按 `datasets/signs_clean/{train,valid,test}/类别/图片` 存放，类别目录为：

`ratt、ox、tiger、rabbit、dragon、snake、horse、goat、monkey、rooster、dog、pig`。

```bash
python -m prepare_data --check-duplicates
```

需要从新下载的原始数据重新清洗时，指定源目录和一个尚不存在的目标目录：

```bash
python -m prepare_data --clean --source "/path/to/raw_signs" --data-dir datasets/signs_clean_v2 --check-duplicates
```

清洗会排除坏图、完全重复图片和标签冲突图片，优先保留测试集、其次验证集中的重复样本；原始图片不修改，统计和清洗结果仅输出到终端，不生成 JSON 或 CSV 文件。默认使用现有的 `datasets/signs_clean`，训练配置中的 `data_dir` 可切换数据集。

### 训练

按需选择模型运行。首次加载预训练权重需要联网，每次实验应在配置中设置不同的 `output_dir`。

```bash
python -m train --config configs/resnet50-baseline.json
python -m train --config configs/vgg16-baseline.json
```

### 评估

训练完成后，加载实验目录中的最佳权重进行评估：

```bash
# 测试集
python -m evaluate --run-dir outputs/resnet50-baseline

# 验证集
python -m evaluate --run-dir outputs/resnet50-baseline --split valid
```

指标、混淆矩阵和逐图预测结果保存在实验目录的 `evaluation-test/` 或 `evaluation-valid/` 下。

### 单图预测

替换为实际图片路径，输出前三个生肖候选及分数：

```bash
python -m predict --both --image "demo-images/03-tiger.jpg"
python -m predict --run-dir outputs/resnet50-02 --image "/path/to/example.jpg"
python -m predict --run-dir outputs/vgg16-07/training-output --input-profile alpha-white-v1 --image "/path/to/example.png"
```

命令行默认使用 CPU，GPU 环境可追加 `--device gpu:0`。`--input-profile` 仅在需要覆盖配置时使用。VGG16-07 演示方案对透明图使用白底，其他实验按实际预处理设置运行。双模型 JSON 按模型名分组，每组包含 `candidates` 数组或 `error` 字段。单模型直接输出数组。`label`、`chinese`、`score` 分别表示英文标签、中文生肖和 softmax 分数。

### VGG16最终模型

已完成9次VGG16独立训练。最终采用07第10轮权重＋白底读取修复，测试Accuracy **93.6364%（618/660）**、macro-F1 **93.6902%**。

在已配置好的GPU环境中训练（已有同编号输出时会拒绝覆盖）：

```bash
python -m vgg_train_run --run-id vgg16-07 --config configs/experiments/vgg16-07.json
```

最终单图预测（替换图片路径，权重与config.json须另行获取并保留在对应目录）：

```bash
python -m vgg_infer predict --run-dir outputs/vgg16-07/training-output --input-profile alpha-white-v1 --image "/path/to/example.jpg" --device cpu
```

通用入口 `predict.py` 会根据配置中的 `run_id=vgg16-07` 自动启用白底处理。使用 `vgg_infer` 时请按上方命令显式指定白底。交付资料：[模块说明](docs/vgg16-module-overview.md)、[实验对比Excel](docs/vgg16-experiment-comparison.xlsx)、[详细实验记录](docs/vgg16-experiments.md)。原始日志、指标和权重保留在本地outputs中。
