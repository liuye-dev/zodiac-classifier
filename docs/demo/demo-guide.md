# 十二生肖识别演示指南

[项目主分支](https://github.com/liuye-dev/zodiac-classifier/tree/main) · [同图复核](../../outputs/README.md#白底处理对照)

## 上台前

1. 在项目根目录运行 `./start-demo.sh`，保持终端开启。Windows 使用 Git Bash。

2. 打开 [本机演示页](http://127.0.0.1:7860/)，按 F11 全屏。先点击下方的牛图预热两种模型。首次识别需加载权重，建议预留半分钟。刷新页面可清空结果，服务仍保留模型缓存。替换同路径的权重文件后，请停止并重新启动服务。

3. 点击“选择图片”打开文件选择框，或将本地文件拖进页面。选图后自动识别。可继续点“更换图片”或直接拖入下一张。支持 JPG、PNG、WebP、BMP，每张最多 20 MB、4000 万像素。上传的原图只在本机内存中处理。

4. 右侧按 ResNet50、VGG16 的顺序展示。最大字是第一名及预测分数，下方从左到右为第二、三名。小于 0.005% 的非零分数显示为“<0.01%”。即使最高分较低也会完整显示前三名。

5. 结束时在启动窗口按 Ctrl+C。网页仅监听本机，报告中请填写项目主分支和模型获取链接。

**备用图片**　`demo/examples/` 的鼠、牛、虎来自验证集。建议先用 `03-tiger.jpg`，再拖入测试集透明鼠图 `datasets/signs_clean/test/ratt/lab112.jpg`，观察两种网络的分数差异。离线包另备 `backup/lab112.jpg` 和验证集龙图 `backup/dragon.jpg`。现场也可选一张主体居中的自摄照片。备用图不参与训练。

## 从代码重新配置

按[快速开始](../../README.md)创建并激活环境。解压组内提供的可信模型包，按下表复制每次实验配套的 `config.json` 和 `best.pdparams`。如有 `labels.json` 和 `input-preprocessing.json`，一并保留以便程序核对。

| 各模型的最佳实验 | 默认实验目录 |
| --- | --- |
| ResNet50-02，第 5 轮 | `outputs/resnet50-02/` |
| VGG16-07，第 10 轮 | `outputs/vgg16-07/` |

旧版 VGG16 交接包中若有 `training-output/`，请将其中的文件直接放入 `outputs/vgg16-07/`。将示例图放入 `demo/examples/`，按下方命令验证后执行 `./start-demo.sh`。页面按文件名顺序列出该目录下的 JPG、JPEG、PNG、WebP 和 BMP 图片，增删图片后刷新页面即可。该目录由本机网页直接提供访问，请只放演示素材。演示无需完整数据集。

双模型预测只解码一次图片，完成白底合成、缩放、裁剪和归一化后，两种模型共用同一份输入。启动脚本支持 `--resnet-dir` 和 `--vgg-dir` 切换实验目录，`--input-profile legacy-rgb-v1` 可让两个模型同时使用旧版 RGB 读取方式。

## 命令行备用方案

激活虚拟环境后，在项目根目录选择一条命令，分别检查双模型或单个模型的输出。

```sh
python -m predict --both --image "demo/examples/03-tiger.jpg"
python -m predict --run-dir outputs/resnet50-02 --image "demo/examples/03-tiger.jpg"
python -m predict --run-dir outputs/vgg16-07 --image "demo/examples/03-tiger.jpg"
```

默认 CPU。已配置 GPU 版 Paddle 的命令行可加 `--device gpu:0`。两组 JSON 的 `score` 乘以 100 即网页百分数。单个模型出错时，双模型命令保留可用结果并返回非零退出码。

## 验收与故障处理

- 使用同一张样例图检查命令行和网页的两组预测，核对候选顺序和分数。

- 缺文件、权重不匹配或类别不一致时检查上述目录，使用同次实验的完整文件。若只显示一组结果，请先处理另一组错误。

- 网页打不开时先看启动窗口。若端口占用，尝试 `./start-demo.sh --port 7861`。内存不足时关闭其他应用，或分别执行单模型命令。

- 上台前在实际展示电脑断网冷启动，连接投影检查后排视距，带上备用图和结果截图。与成员 1 核对报告中的分支地址、模型下载权限和数据说明，使用无登录窗口试下载。
