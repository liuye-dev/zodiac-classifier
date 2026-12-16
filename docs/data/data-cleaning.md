# 数据集下载与清洗

从 [Kaggle Chinese Zodiac Signs](https://www.kaggle.com/datasets/elderyouth/chinese-zodiac-signs) 下载原始图片，解压至 `datasets/raw/`。该目录应直接包含 `train/`、`valid/` 和 `test/`，每个集合包含 12 个类别目录。如解压后多了一层目录，将 `--source` 指向实际包含这三个集合的目录。

## 首次清洗

按[快速开始](../../README.md)配置并激活环境。在项目根目录运行以下命令，目标目录须尚未创建。

```sh
python -m prepare_data --clean --source datasets/raw --data-dir datasets/signs_clean --check-duplicates
```

程序保留原始划分，剔除无法解码的图片和标签冲突组。同类完全重复的文件优先保留测试集样本，其次是验证集。输出可能与原图共享硬链接，请避免直接改写图片内容。

## 已有清洗数据

```sh
python -m prepare_data --check-duplicates
```

| 训练集 | 验证集 | 测试集 | 合计 | 跨集合完全重复 |
| ---: | ---: | ---: | ---: | ---: |
| 7,185 | 650 | 660 | 8,495 | 0 对 |

三个集合都应包含 12 类。数量不一致时，先核对原始版本和目录层级，再对照[逐类统计与清洗记录](dataset-guide.md)。如需重新清洗，请指定新的目标目录，例如 `datasets/signs_recheck`。
