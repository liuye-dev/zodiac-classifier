# 实验记录

ResNet50 共 6 组，VGG16 共 9 组，每组训练 10 轮。experiment-summary.csv 汇总这 15 组历史实验的配置、最佳验证指标、训练耗时和硬件信息。loop_seconds 是训练循环累计时间，process_seconds 还包含初始化等开销。新实验不会自动追加到该表。

每组目录都有相同的五个文件。

| 文件 | 内容 |
| --- | --- |
| config.json | 实验配置 |
| labels.json | 分类输出与类别的对应顺序 |
| model.txt | 网络结构 |
| history.csv | 每轮学习率、训练损失、验证指标和耗时 |
| best-validation.json | 验证准确率最高的轮次及指标，同分取较早轮次 |

仅 resnet50-02（第 5 轮）和 vgg16-07（第 10 轮）保留 best.pdparams 与 evaluation-test/。测试目录包含 metrics.json、per_class.csv、confusion_matrix.csv、predictions.csv 和记录权重摘要的 input-preprocessing.json。两组均使用 CPU 和相同的 660 张测试图片。

## 历史数据说明

- ResNet50 六组及 VGG16-07 保留原训练记录。其余 VGG16 组的逐轮与最佳指标来自原实验工作簿，配置按项目实验配置和工作簿整理，Paddle 版本沿用该批实验记录，类别和网络结构参照 07 组并按各组 Dropout 还原。没有重新训练或补造权重。
- CSV 空字段和 JSON 的 null 表示历史记录未提供该项。VGG16-09 曾对透明图合成白底，当前代码统一直接转 RGB，单靠配置不能复现该差异。
- 本地 archive/legacy-records.zip 保留原始汇总、历史测试结果和旧的独立验证记录。旧版 VGG16 测试正确 618 张，本次为 617 张。制图只使用当前 evaluation-test/ 的数据。
- Git 忽略权重和本地归档。已记录的实验目录受防覆盖保护，再次训练请在配置中指定新的 output_dir。
