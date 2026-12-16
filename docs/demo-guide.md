# 十二生肖识别演示指南

[演示分支](https://github.com/liuye-dev/zodiac-classifier/tree/moyi-6-1) · [同图复核](dual-integration.md) · [成员 6 答辩稿](member-6-presentation.md)

## 上台前

1. 在已配置的项目目录双击 `start-demo.cmd`。使用 Windows x64 离线包时，先完整解压到短路径（如 `D:\ZodiacDemo`），再双击其中的同名文件。保持终端开启。
2. 打开 [本机演示页](http://127.0.0.1:7860/)，按 F11 全屏。先点击下方的牛图预热两种模型。首次识别需加载权重，建议预留半分钟。刷新页面可清空结果，服务仍保留模型缓存。
3. 点击“选择图片”打开文件选择框，或将本地文件拖进页面。选图后自动识别。可继续点“更换图片”或直接拖入下一张。支持 JPG、PNG、WebP、BMP，每张最多 20 MB、4000 万像素。上传的原图只在本机内存中处理。
4. 右侧按 ResNet50、VGG16 的顺序展示。最大字是第一名及预测分数，下方从左到右为第二、三名。小于 0.005% 的非零分数显示为“<0.01%”。即使最高分较低也会完整显示前三名。
5. 结束时在启动窗口按 Ctrl+C。网页仅监听本机，报告中请填写演示分支和模型获取链接。

**备用图片**　`demo-images/` 的鼠、牛、虎来自验证集。建议先用 `03-tiger.jpg`，再拖入测试集透明鼠图 `datasets/signs_clean/test/ratt/lab112.jpg`，观察两种网络的分数差异。离线包另备 `backup/lab112.jpg` 和验证集龙图 `backup/dragon.jpg`。现场也可选一张主体居中的自摄照片。备用图不参与训练。

## 从代码重新配置

使用 Python 3.12 和 uv。联网安装依赖后即可离线演示。在解压的源码根目录或已切换到 `moyi-6-1` 的仓库执行以下 PowerShell 命令。已配置的电脑无需重建环境。

```powershell
uv venv --python 3.12
uv pip install -r requirements-demo.txt
uv pip check
.\.venv\Scripts\python.exe -X utf8 -m install_resnet "D:\project\resnet50-model\resnet50-for-member-6.zip"
.\.venv\Scripts\python.exe -X utf8 -m install_vgg "D:\project\vgg16-model\vgg16-model.zip"
.\.venv\Scripts\python.exe -X utf8 -m tests.check_both
.\.venv\Scripts\python.exe -X utf8 -m demo --open
```

压缩包须从组内单独取得，按实际位置改路径。仅使用可信权重。安装器验证原始交接包或清单摘要，可重复运行，遇到已有的不同文件会停止。ResNet50 只安装最佳权重、配置、标签及训练和验证记录。最后一轮权重和优化器留在压缩包内。VGG16 安装器同时提供三张示例图。

| 模型 | 默认实验目录 | 预处理 |
| --- | --- | --- |
| ResNet50-02，第 5 轮 | `outputs/resnet50-02/` | `legacy-rgb-v1`，直接转 RGB |
| VGG16-07，第 10 轮 | `outputs/vgg16-07/training-output/` | `alpha-white-v1`，透明区域合成白底 |

每个目录必须同时有 `config.json` 和 `best.pdparams`。若有 `labels.json`，须与 `zodiac/common.py` 中的顺序一致。VGG16-07 按配置中的 `run_id` 自动启用白底处理。如需另一个实验，启动时可通过 `--resnet-dir`、`--vgg-dir` 和 `--vgg-profile` 覆盖。单图预测无需完整数据集。

## 命令行备用方案

在项目根目录运行。离线包把下列 `.\.venv\Scripts\python.exe` 换成 `.\runtime\python.exe`。macOS 和 Linux 可激活虚拟环境后使用 `python`。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m predict --both --image "demo-images/03-tiger.jpg"
.\.venv\Scripts\python.exe -X utf8 -m predict --run-dir outputs/resnet50-02 --image "demo-images/03-tiger.jpg"
.\.venv\Scripts\python.exe -X utf8 -m predict --run-dir outputs/vgg16-07/training-output --image "demo-images/03-tiger.jpg"
```

默认 CPU。已配置 GPU 版 Paddle 的命令行可加 `--device gpu:0`。两组 JSON 的 `score` 乘以 100 即网页百分数。单个模型出错时，双模型命令保留可用结果并返回非零退出码。

## 验收与故障处理

- `python -m unittest discover -v` 检查配置、透明图、坏图、低分保留及单模型异常等情况。`python -m tests.check_both` 禁止测试进程发起 Python 网络连接，核对两套权重、三张样例和文件与内存输入的一致性，结果在 `outputs/member6/dual-samples.json`。
- 缺文件、权重不匹配或类别不一致时检查上述目录，使用同次实验的完整文件。若只显示一组结果，请先处理另一组错误。
- 网页打不开时先看启动窗口。若端口占用，尝试 `.\start-demo.cmd --port 7861`。内存不足时关闭其他应用，或分别执行单模型命令。
- 上台前在实际展示电脑断网冷启动，连接投影检查后排视距，带上备用图和结果截图。与成员 1 核对报告中的分支地址、模型下载权限和数据说明，使用无登录窗口试下载。
