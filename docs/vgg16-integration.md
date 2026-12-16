# VGG16-07 集成复核记录

2026 年 12 月 14 日，成员 6 在 Windows、Python 3.12.13、PaddlePaddle 3.3.1、CPU 环境完成复核。使用成员 4 交付的第 10 轮权重，未重新训练。训练采用 `legacy-rgb-v1`，最终推理和本次复评采用 `alpha-white-v1`。透明图合成到白底，其他图片沿用 RGB 读取。验证和测试均使用 Resize(256)、CenterCrop(224) 和相同的归一化参数。

## 完整测试集

| 指标 | 本次复评 | 交接清单 |
| --- | ---: | ---: |
| 正确数 / 测试数 | 618 / 660 | — |
| Accuracy | 93.6364% | 93.6364% |
| Macro-Precision | 93.8906% | — |
| Macro-Recall | 93.6364% | — |
| Macro-F1 | 93.6902% | 93.6902% |

每类 55 张，共 42 次误判。逐图导出有 660 个不同文件路径，按真实与预测标签重算的混淆矩阵、精确率、召回率和 F1 均与评估输出一致。最大的一组单向混淆是 5 张蛇图被预测成龙。详见[混淆矩阵](vgg16-07-confusion.csv)和[分类指标](vgg16-07-per-class.csv)。

## 交接与复现

- 成员 4 的推理代码取自 [wy/vgg 的 67e3e7a](https://github.com/liuye-dev/zodiac-classifier/commit/67e3e7a0baef07da895c0a27d0518e72b728de37)。`vgg_infer.py`、`vgg_preprocessing.py`、`vgg_additional.py` 的源文件摘要与清单一致。
- 权重 SHA-256 为 `029e1a78e27efc75249268912e525138a77beac8328de529a290fc5e77ef8991`。
- 配置 SHA-256 为 `b1474fb2a9a225461b1afa50ed6d40b2b62470f230084e4bdf0799ceff52435b`。

按[演示指南](demo-guide.md)安装模型。单图演示无需完整数据集。复评时需要 `datasets/signs_clean/test/`，使用原配置的批大小 4。下列输出路径必须不存在，重复评估时换新目录。

```powershell
.\.venv\Scripts\python -m vgg_infer evaluate --run-dir outputs/vgg16-07/training-output --input-profile alpha-white-v1 --split test --device cpu --output-dir outputs/vgg16-07/member6-test
```

本次评估用时约 138 秒。完整结果保留在上述本地目录，包括 `metrics.json`、`predictions.csv`、`per_class.csv`、`confusion_matrix.csv` 和 `input-preprocessing.json`。演示包、权重、图片、含本机路径的逐图结果及截图不随 Git 上传。

## 演示与回归检查

| 图片 | 来源 | 网页前三名 | 本机截图 |
| --- | --- | --- | --- |
| `01-ratt.jpg` | 验证集 | 鼠、兔、猴 | `demo-1.png` |
| `02-ox.jpg` | 验证集 | 牛、羊、马 | `demo-2.png` |
| `03-tiger.jpg` | 验证集 | 虎、狗、兔 | `demo-3.png` |
| `ratt/lab112.jpg` | 测试集透明图 | 鼠 49.28%、龙 23.99%、兔 8.41% | `test-1.png` |
| `snake/00000277.jpeg` | 测试集误判 | 龙 75.67%、鼠 9.77%、牛 4.00% | `test-2.png` |

三张验证图与本地验证集相应原图的文件摘要一致，首选类别和分数均符合交接清单。网页与命令行中的透明鼠图排序和显示精度下的分数一致。截图存于 `outputs/vgg16-07/`。验证样例分数显示为 100.00%，仅代表模型对这些输入的输出，不能用来估算整体准确率。

Gradio 6.33.0 下，固定推理线程后连续刷新页面四次并重新上传不同图片，结果均与逐图评估一致。首次点击约 5.98 秒，缓存后的三次分别约 0.90、0.88、0.89 秒。浏览器测试限制请求到本机站点，`tests.check_vgg` 独立限制 Python 套接字连接。以上为接入 ResNet50 前的历史记录。当前页面、双模型同图结果和验收环境见[双模型复核记录](dual-integration.md)。
