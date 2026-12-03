# 首轮结果的比较依据

## 两种训练设置各自回答什么

同一直接混合基线，第 100 轮在温度 1、无增强时为 18.71%，在历史温度 4、裁剪和翻转设置下为 28.52%。两项设置同时变化，9.81 个百分点的差值不能单独归因于温度、增强或任务参数。历史 T0264 的 31.43% 与同设置基线的差值为 2.91 个百分点。两者均为已有汇总值，本次未重跑。[项目比较表](../program.md)

Hinton、Vinyals 与 Dean 在第 2 节式（1）定义温度对类别概率的作用。即使保留同一组输入和原始预测，温度也会改变相对类别权重，因此 T1 与 T4 分组有数学依据。论文允许使用无标签迁移集，也讨论有真值时额外加入监督的情形。后者超出本项目候选侧的数据范围。原文没有测量本项目的两种训练设置。[蒸馏原文，第 2 节](https://arxiv.org/pdf/1503.02531)

## 末态如何解释

Dwork 等讨论了根据先前评估反馈选择下一模型时，模型如何依赖反复使用的评估集。固定报告第 100 轮可以避免本次在逐轮曲线上挑选最高点；此前根据同一官方测试集作出的模型及方案选择仍影响结论。现有聚合准确率无法估算这一选择带来的偏差幅度。[NeurIPS 2015 原文](https://proceedings.neurips.cc/paper_files/paper/2015/file/bad5f33780c42f2588878a9d07405083-Paper.pdf)

Recht 等重新收集 CIFAR-10 和 ImageNet 测试数据。尽管新数据上的准确率下降，原测试集上较好的模型通常仍有优势。作者指出重采图像难度的变化也能解释下降。该研究没有评估 CIFAR-100；本项目可以如实报告固定测试集上的同条件差值，独立样本上的效应大小仍待验证。[ICML 2019 原文](https://proceedings.mlr.press/v97/recht19a.html)

## 核查记录

2026-12-03 通过公开论文编号、出版页和查询词 `reusable holdout adaptive data analysis` 核对上述文献。检索未提交本地数据或实验数值。本次工作仅涉及文献核查，新增 GPU 用时为 0。

文献核查借助仓库中的 paper-lookup 和 scientific-brainstorming。arXiv 记录列出的作者是 Timothy Kassis、Vinayak Agarwal、Yuhuan He、Darshil Patel、Aubrey M. Brueckner，最新修订 v2 发布于 2026-09-02。该文描述技能库及文档开销，未开展任务级评测。[Scientific Agent Skills](https://arxiv.org/abs/2609.00065)
