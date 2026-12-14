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
├── demo.py / demo.css    # 本地 Gradio 演示界面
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

### 本地可视化演示

在上述 Python 3.12 环境中安装可选界面依赖，使用 CPU 启动。只做命令行预测时无需安装 Gradio。

```bash
uv pip install -r requirements-demo.txt
python -m demo --open
```

浏览器打开 [本机演示页](http://127.0.0.1:7860/)，上传图片或点击内置示例，选择 ResNet50、VGG16 或双模型对比，点击“开始识别”。按 Ctrl+C 停止服务。Windows 已配置环境后也可以双击 `start-demo.cmd`。

**训练产物需要单独获取。** 每个实验目录都要有同一次训练的 `config.json` 和 `best.pdparams`。默认查找 `outputs/resnet50-baseline/` 和 `outputs/vgg16-07/training-output/`。可用 `--resnet-dir` 和 `--vgg-dir` 指定实际目录。未提供模型时仍可预览图片，页面会提示缺少的文件。单图识别无需完整训练集。

收到成员 4 的原始交接压缩包后，在项目根目录运行以下命令。将路径替换为本机实际文件位置。安装器校验清单和各文件 SHA-256，不覆盖不同内容。只需 VGG16 时可直接启动，无需等待 ResNet50。

```bash
python -m install_vgg "/path/to/vgg16-model.zip"
python -m tests.check_vgg
python -m demo --open
```

[成员 6 的 VGG16 复核记录](docs/vgg16-integration.md) 包含完整测试集指标、复现命令和样例来源。[演示指南](docs/demo-guide.md) 包含权重交接、VGG16 透明图选项、离线验收和故障处理。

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
python -m predict --run-dir outputs/resnet50-baseline --image "/path/to/example.jpg"
python -m predict --run-dir outputs/vgg16-07/training-output --input-profile alpha-white-v1 --image "/path/to/example.png"
```

命令行默认使用 CPU，GPU 环境可追加 `--device gpu:0`。`--input-profile` 仅在需要覆盖配置时使用。VGG16-07 演示方案对透明图使用白底，其他实验按实际预处理设置运行。输出为 JSON 数组，`label`、`chinese`、`score` 分别表示英文标签、中文生肖和 softmax 分数。
