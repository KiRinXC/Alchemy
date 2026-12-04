# E0061 · Joint 的蒸馏温度与中心化 log 概率 MSE

## 比较条件

在 Top-12 的直接混合初值 H 上检验温度高于 4 时的训练效果。已有 B 种子 42、1、2 的原图 Joint 第 100 轮均值从 T1 的 18.82% 升到 T4 的 27.67%。本次快速扫描固定 B seed 42，该种子的 T1 为 18.71%，T4 为 27.71%。两份参照均以公共 BN 缓冲起步。[T1 对照中的 Top-12、finetuned_train、public_update](../../../results/lab/02_buffer/parameter_buffer/resnet18/c100/a_seed_42/b_seed_42/results.csv) · [T4 对照](../E0048/results/t4/b_seed_42/H/summary.json)

所有新组从 E0048 T4 H 的同一份未训练状态开始。可见参数取 A 的微调值，其余参数及 BN 缓冲取 B 的公共初值，分类头由 B 的独立随机流初始化。A seed、查询 seed 和 B seed 均为 42。固定同一批 500 张 CIFAR-100 原图和缓存的 100 类软标签，输入为 32×32，无增强。训练时全部参数共同更新，BN 正常更新。每组重置至同一训练随机状态与批次顺序，batch 64，共 100 轮、800 次 SGD。初始学习率 0.1，第 61 轮起为 0.01，动量 0.5，权重衰减 0.0005。

## 五种损失设置

令 `q` 为缓存的教师概率，`z` 为 B 的 logits，`center(x)` 表示每张图的向量减去该图在 100 类上的算术均值。

- `t6`、`t8`、`t12`、`t16` 分别取对应温度。教师目标为 `softmax(log(q)/T)`，训练损失为 `−T² × mean_batch(sum_class(target × log_softmax(z/T)))`。沿用 T4 的软交叉熵实现，概率下限为 `1e-30`。
- `centered_logp_mse` 直接训练 `mean((center(z) − center(log(q)))²)`，在样本和类别上取均值。按用户指定的直接 MSE 使用系数 1。按梯度尺度比较时，温度平方缩放的软交叉熵在高温极限对应此均方误差的一半。

用本地缓存检查零值、最小值与小概率项，并在同一缓存上用 float64 参照核验重加权的数值精度。新增教师查询数为零。

[本实验入口](run.py) 沿用 [Joint 的批次顺序、评估与整轮恢复](../../src/combination_training.py)，复用 [SGD 和温度软交叉熵的训练实现](../E0001/run.py)。本实验在加载时逐项核对 E0048 的 H 初值，增加直接 MSE 分支。检查点的 `training` 字段保存 Exp03 的基础配置，`loss` 和 `temperature` 给出本组实际使用的损失设置。

## 指标与执行

主指标为官方 10,000 张测试图上固定第 100 轮的 top-1 准确率，并记录逐轮曲线、同集 Best 和较晚并列轮次。按各组末轮与同种子 T4 的百分点差比较。温度选择具有探索性，范围限于所测网格、当前初值、查询池和 B 种子。

从 `autopaper/` 用 `../.venv/bin/python -B -u experiments/E0061/run.py --resume --max-seconds 690` 顺序执行五组，共用项目 GPU 锁。组结果在 [results/b_seed_42/](results/b_seed_42/)。进程的完整墙钟计入第二周期余额，首轮五组预留最多 720 GPU 秒。[运行账本](../../state.md)
