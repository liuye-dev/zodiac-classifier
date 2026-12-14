# 十二生肖识别演示指南

[项目仓库](https://github.com/liuye-dev/zodiac-classifier) · [数据说明](dataset-guide.md) · [成员 6 报告与答辩稿](member-6-presentation.md)

## 首次配置

在项目根目录执行。Windows PowerShell 可以直接调用虚拟环境中的 Python，无需修改执行策略。首次安装需要联网。

```powershell
uv venv --python 3.12
uv pip install -r requirements-demo.txt
uv pip check
.\.venv\Scripts\python -c "import paddle, gradio, PIL, numpy; print(paddle.__version__, gradio.__version__, paddle.device.get_device())"
```

已在 Windows、Python 3.12.13、PaddlePaddle 3.3.1 CPU、Gradio 6.33.0 下验证。macOS 或 Linux 使用 `source .venv/bin/activate`，再用 `python` 运行下文命令。只运行单图命令时可安装 `requirements.txt`。

## 安装 VGG16-07

从成员 4 获取原始 `vgg16-model.zip`。以下命令在 `moyi-6-1` 分支运行，将压缩包路径换成实际位置。该分支已包含推理需要的三个 VGG 模块。

```powershell
.\.venv\Scripts\python -m install_vgg "D:\project\vgg16-model\vgg16-model.zip"
.\.venv\Scripts\python -m tests.check_vgg
```

安装器核对交接清单的摘要并验证所有文件，再将模型写到下表所列目录。说明和清单放在 `outputs/vgg16-07/handoff/`。同一包可重复安装。遇到不同文件请先核对版本。第二条命令禁止测试进程发起 Python 套接字连接，验证三张图片的首选类别与分数，结果写入 `outputs/vgg16-07/member6-samples.json`。

## 模型文件与交接

每个实验分别索取训练保存的 `config.json` 和 `best.pdparams`，有 `labels.json` 时一并复制。只加载组内可信来源的权重。将实验编号、验证结果、训练日志、预处理方式和文件校验值一并留存。`outputs/` 已被 Git 忽略。

| 来源 | 演示默认目录 | 交接时核对 |
| --- | --- | --- |
| 成员 3，ResNet50 | `outputs/resnet50-baseline/` | 这是基线默认路径，最终实验编号由成员 3、5 确认。保留实际目录名，用 `--resnet-dir` 指定 |
| 成员 4，VGG16 | `outputs/vgg16-07/training-output/` | 已核对第 10 轮权重及 `alpha-white-v1` 白底读取，见[复核记录](vgg16-integration.md) |

ResNet50 尚待交接，可向成员 3 索取以下材料。

> 请发下最终实验编号、同一目录里的 config.json、best.pdparams、labels.json（如有）、训练日志和验证结果。请注明图片预处理方式，并给一张已验证的图片和对应前三名分数，方便我在展示电脑上核对。

不要用旧版 ResNet18 的权重。不要把基线模板改名当作实际训练配置。配置和权重不在同一层时，`--run-dir` 应指向同时含这两个文件的目录。若有类别清单，程序会校验它与 `zodiac/common.py` 的顺序是否一致。

## 启动并演示

```powershell
.\.venv\Scripts\python -m demo --open
```

Windows 也可双击 `start-demo.cmd`。打开 [本机演示页](http://127.0.0.1:7860/)，保持终端开启。默认仅监听本机。界面依次运行所选模型，未收到权重时只显示提示。若只有一个模型可用，双模型模式会保留它的结果。

1. 从本机上传 JPG、PNG 或 WebP 图片，或点选下方示例。网页上传限制为 20 MB。
2. 选择模型并点击“开始识别”，等待前三名和百分比出现。收到两份权重后，再用“双模型对比”查看相同输入的两组分数。
3. 换图后重新识别。关闭服务时在启动终端按 Ctrl+C。

界面优先显示交接包里的三张验证集图片，分别是 `demo-images/01-ratt.jpg`、`02-ox.jpg`、`03-tiger.jpg`。第一次点击需要加载网络，建议上台前先试一次。后续相同模型使用内存缓存。

如果缺少这组图片，备用示例位于 `datasets/signs_clean/test/` 下的 `tiger/00000004.jpg`、`rabbit/00000004.jpg`、`horse/00000004.jpg` 和 `dog/00000004.jpg`。只有本地存在的示例才会出现。它们来自测试集，演示时应注明来源。另备一张组员自行拍摄且主体清晰的动物照片，用上传功能测试。无需为了单图预测下载整个数据集。

若实验目录不同，保留真实编号。例如 ResNet50 最终选定 03 时可以执行以下命令。

```powershell
.\.venv\Scripts\python -m demo --resnet-dir outputs/resnet50-03 --vgg-dir outputs/vgg16-07/training-output --vgg-profile alpha-white-v1 --open
```

网页和 `predict.py` 都按训练配置中的 `run_id=vgg16-07` 自动选择白底方案，移动目录不影响识别。其他实验默认按 `input_profile` 设置读取，缺省使用 `legacy-rgb-v1`。网页可用 `--vgg-profile alpha-white-v1` 覆盖，且只影响 VGG16。白底处理只改变透明图的解码，不修改原文件或训练配置。主分支的 `evaluate.py` 沿用原始读取方式，复现白底方案的测试指标需使用成员 4 对应的评价流程。

## 命令行备用方案

如界面不可用，进入项目根目录，将目录和图片路径替换为展示电脑上的实际路径。命令行使用 `--input-profile` 选择白底读取。

```powershell
.\.venv\Scripts\python -m predict --run-dir outputs/resnet50-baseline --image "datasets/signs_clean/test/tiger/00000004.jpg" --device cpu
.\.venv\Scripts\python -m predict --run-dir outputs/vgg16-07/training-output --image "demo-images/03-tiger.jpg" --input-profile alpha-white-v1 --device cpu
```

结果按分数从高到低排列。界面将命令行的 `score` 转成百分比并保留两位小数。三项之和可能小于 100%，其余分数属于另九类。

## 现场验收

- [x] VGG16-07 已核对配置、权重摘要、验证样例和完整测试集结果。
- [ ] 核对 ResNet50 配置和权重的来源、实验编号、校验值。Windows 可用 `Get-FileHash 路径 -Algorithm SHA256`。
- [ ] 断网后重新启动服务，分别用两种模型预测同一张已知样本，和成员 3、4 提供的结果核对。
- [ ] 更换一张合法图片，检查是否清除旧结果。用透明 PNG 核对 VGG16 白底预处理。
- [ ] 实测双模型对比耗时，留存截图、命令行输出和备用图片。确认在 160–180 秒内可以完成讲述和操作。
- [ ] 与成员 1 使用无登录浏览器检查报告首页的仓库和模型下载链接。在干净目录按说明安装、下载并运行。报告首页应给出可访问的仓库地址，本机回环地址只用于现场展示。

## 故障排查

| 现象 | 处理 |
| --- | --- |
| 等待模型文件 | 核对目录层级、`config.json` 和 `best.pdparams`。放好后重新识别 |
| 提示权重、类别顺序或模型不匹配 | 核对真实实验包和模型选项，重新获取同一次训练的完整文件 |
| 图片无法读取 | 换用能正常打开的 JPG 或 PNG，检查路径和大小 |
| 找不到 gradio 或 paddle | 使用项目的 `.venv`，重新执行 `uv pip install -r requirements-demo.txt` |
| 端口占用 | 已运行时直接打开本机演示页，或追加 `--port 7861` 后打开对应端口 |
| GPU 不可用 | 演示界面默认使用 CPU。命令行去掉 GPU 参数或改用 `--device cpu` |
| 内存不足 | 先关闭占内存的应用，单独运行一个模型，必要时改用命令行 |

## 无正式权重时的自检

```powershell
.\.venv\Scripts\python -m unittest discover -v
.\.venv\Scripts\python -m tests.smoke_models
```

第二条命令在临时目录构造两种网络，将分类头设为已知输出，以验证权重读写、前向传播、排序和概率转换。需预留约 1 GB 临时磁盘空间和足够内存。测试完成后自动清理，不能将测试结果用于报告的模型准确率。
