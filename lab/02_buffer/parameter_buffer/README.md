# Lab02：Parameters / Buffers

在 CIFAR-100 / ResNet18 上比较已知私有模型状态的初始化与训练方式，以分类准确率衡量任务能力。未知私有参数对应受保护位置，使用 B 的公共初始化并参与训练。已知私有参数包括其余参数和其中的 BN affine。BN 运行统计量单独处理。实验未测量未知参数与其真实值的距离。

| 文件 | 用途 |
|---|---|
| [protocol.md](protocol.md) | 状态定义、固定输入、训练、失败处理与结果统计口径 |
| [config.toml](config.toml) | 种子、保护范围与策略顺序 |
| [train.py](train.py) | 原始实验与基线复用 |
| [report.py](report.py) | 将已保存的测量整理为 CSV、总表与三张主图 |
| [plot.py](plot.py) | 训练流程的绘图入口，调用同一报告生成逻辑 |
| [compat.py](compat.py) | 校验目录迁移前保存的运行配置与源码指纹 |

[结果分析](../../../results/lab/02_buffer/parameter_buffer/resnet18/c100/a_seed_42/b_seed_42/README.md)收录 96 个单元的测量结果、汇总图表和发散情况。[权重目录](../../../weights/lab/02_buffer/parameter_buffer/resnet18/c100/a_seed_42/b_seed_42/)保存新增组的权重与运行进度。另一套划分见 [nonbn_bn](../nonbn_bn/README.md)，两套实验入口见 [Lab02 总览](../README.md)。

在项目根目录运行 `.venv/bin/python -B lab/02_buffer/parameter_buffer/report.py` 可从既有记录重新生成主报告。

图表仅包含 `accuracy_heatmap.png`、`topk_accuracy.png`、`mean_accuracy_heatmap.png`，以及汇总热力图的矢量版 `accuracy_heatmap.pdf`。

训练入口如下；本次全部 76 个唯一组均已处理，报告直接复用已有记录。

```bash
.venv/bin/python -B lab/02_buffer/parameter_buffer/train.py --dry-run
.venv/bin/python -B lab/02_buffer/parameter_buffer/train.py
```

中断后使用 `.venv/bin/python -B lab/02_buffer/parameter_buffer/train.py --resume`。恢复会跳过已完成或已记录发散的组；未完成组从原初始化重新运行。全部组已处理时，恢复入口只读核验后退出，不重写记录或图表；重新生成报告使用上面的 `report.py` 命令。
