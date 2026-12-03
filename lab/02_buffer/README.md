# Lab02：模型状态利用方式对照

Lab02 包含两套并列实验，比较已知模型状态的初始化来源和后续处理方式。未知私有参数均使用公开初始化并训练，分类头沿用 B 的独立随机初始化协议。

| 实验 | 状态划分 | 结果 |
|---|---|---|
| [parameter_buffer](parameter_buffer/README.md) | Parameters / Buffers：BN affine 归入参数，运行统计单独处理 | [结果与分析](../../results/lab/02_buffer/parameter_buffer/resnet18/c100/a_seed_42/b_seed_42/README.md) |
| [nonbn_bn](nonbn_bn/README.md) | Non-BN Parameters / BN：BN affine 与运行统计作为整体处理 | [结果与分析](../../results/lab/02_buffer/nonbn_bn/resnet18/c100/a_seed_42/b_seed_42/README.md) |

两套实验各自维护代码、配置、协议及运行入口。`nonbn_bn` 的训练结果全部独立运行，不复用 `parameter_buffer` 的成绩或训练权重。

代码、结果和权重采用相同的目录划分：

```text
lab/02_buffer/                       # 各实验代码、配置和协议
├── README.md
├── parameter_buffer/
└── nonbn_bn/

results/lab/02_buffer/               # 各实验记录、图表和分析
├── parameter_buffer/
└── nonbn_bn/

weights/lab/02_buffer/               # 各实验权重和恢复进度
├── parameter_buffer/
└── nonbn_bn/
```

每套实验的结果和权重子目录下均按模型、数据集、A 种子、B 种子继续组织。复现与报告生成命令见各自 README，具体训练和统计规则见各自 `protocol.md`。
