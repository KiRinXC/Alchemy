# Lab02：Non-BN Parameters / BN

`nonbn_bn` 将 BN affine 参数与运行统计量作为整体，独立比较完整 BN 与已知非 BN 参数的四种初始化、冻结和训练策略。未知私有参数始终公开初始化并训练，分类头沿用 B 的独立随机初值。

它与 [parameter_buffer 实验](../parameter_buffer/README.md)并列，分别保存各自的代码、配置、结果和权重，入口见 [Lab02 总览](../README.md)。96 个单元在验证内部等价性后对应 76 个唯一组，全部重新训练，不复用任何旧 B 模型或成绩。

本次运行已结束：75 组完成、1 组数值发散，全部 96 个单元已有记录。完整图表、最佳组合和两套划分的对照分析见 [实验结果](../../../results/lab/02_buffer/nonbn_bn/resnet18/c100/a_seed_42/b_seed_42/README.md)。

| 文件 | 用途 |
|---|---|
| [protocol.md](protocol.md) | 状态划分、固定输入、训练、统计与对照协议 |
| [config.toml](config.toml) | 独立的种子、范围、模型及训练配置 |
| [train.py](train.py) | 初始化验证、独立训练、失败记录与组级恢复 |
| [report.py](report.py) | 从本次结果生成总表及三张指定图表 |

在项目根目录执行：

```bash
.venv/bin/python -B lab/02_buffer/nonbn_bn/train.py --dry-run
.venv/bin/python -B lab/02_buffer/nonbn_bn/train.py
```

中断后追加 `--resume`；完成或已记录发散的组跳过，未完成组从原初值重新运行。全部组已处理时，只读核验后退出，不重写记录或图表。独立重新生成报告：

```bash
.venv/bin/python -B lab/02_buffer/nonbn_bn/report.py
```

结果位于 `results/lab/02_buffer/nonbn_bn/resnet18/c100/a_seed_42/b_seed_42/`，权重与恢复进度位于 `weights/lab/02_buffer/nonbn_bn/resnet18/c100/a_seed_42/b_seed_42/`。输出仅包含完整结果表、历史、摘要、保护集合、准确率总表，以及 16×7 热力图、2×2 曲线、4×4 均值图和汇总热力图 PDF。
