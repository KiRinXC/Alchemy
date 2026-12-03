# Lab02：Non-BN Parameters / BN

**实验标识：** `lab02_buffer/nonbn_bn`。本实验将完整 BN 模块与已知非 BN 私有参数分开，研究两类状态的初始化及冻结、训练方式对玩家 B 分类准确率的影响。它与 [Parameters / Buffers 实验](../parameter_buffer/protocol.md)独立，两套实验按 `nonbn_bn` 与 `parameter_buffer` 并列组织，原始测量记录和权重保持不变。

## 1. 模型状态与实验矩阵

| 状态 | 范围 | 初始化与处理 |
|---|---|---|
| 未知私有参数 | 作者排名前 k 项 weight 与固定 `last_linear.bias` | 公开初始化，始终训练 |
| 已知非 BN 私有参数 | 未受保护且不属于 BN 模块的 Parameters | 公开或微调初始化，冻结或训练 |
| 完整 BN 状态 | BN weight、bias、running_mean、running_var、num_batches_tracked | 五类状态整体选择公开或微调初始化，冻结或训练 |

通过 `BatchNorm2d` 模块类型识别当前 ResNet18 的 BN，包含下采样分支。当前模型有 20 个 BN 模块、40 个 affine 参数张量和 60 个缓冲区。程序验证全部缓冲区属于 BN，并拒绝保护集合与 BN affine 参数相交的配置。

公开状态 M0 为公开 ImageNet 预训练主干与 B 的独立随机分类头。微调状态 M1 为固定玩家 A 的 checkpoint。B 分类头沿用 `exp/03_topk` 的独立随机流；本实验六个 Top-k 均保护完整分类头，不复制 A 的任务头。

| 已知非 BN 参数 ↓ / 完整 BN → | 公开冻结 | 公开训练 | 微调冻结 | 微调训练 |
|---|---|---|---|---|
| 公开冻结 | 新训练 | 新训练 | 新训练 | 新训练 |
| 公开训练 | 新训练，共享 Top-k | All-Shield，新训练，共享 Top-k | 新训练，共享 Top-k | 新训练，共享 Top-k |
| 微调冻结 | 新训练 | 新训练 | 新训练 | 新训练 |
| 微调训练 | 新训练 | 新训练 | 新训练 | TS Joint，新训练 |

TS 是 TensorShield 的简称。原 TS Freeze 冻结已知微调参数和 BN affine，但更新 BN 运行统计；它不属于本矩阵，不能将任何完整 BN 冻结组合标记为 TS Freeze。

冻结参数通过 `requires_grad=False` 实现，优化器只接收可训练参数。冻结 BN 时同时冻结 affine 与全部缓冲区：每次 `model.train()` 后单独将 BN 设为 `eval()`，模型其余部分保留训练模式。训练 BN 时，其 affine 正常计算梯度，运行统计与计数正常更新。评测返回时恢复进入前的模型模式及相应 BN 模式。

## 2. 范围、去重与独立性

只研究 Top-10、11、12、13、14、15。直接使用既有 `rank.tsv` 的 `author_rank`，保护前 k 项及固定分类头 bias，不重新排序或修改保护策略。

16 种组合对应 96 个矩阵单元。已知非 BN 参数采用公开初始化并训练时，所有非 BN 参数的实际初值与梯度开关都不再依赖 k；BN 独立于保护集合。程序逐张量核对完整模型状态及可训练参数集合，验证优化器顺序、训练设置与随机批次不因 k 改变后，该行四种 BN 策略分别训练一次。实际共重新运行 **76 个唯一组**，共享单元引用同一个 `group`，不是六次独立重复。

全部唯一组均从指定初值重新训练，包括 All-Shield 与 TS Joint。训练与报告生成不读取 `parameter_buffer` 的准确率、历史、训练进度或 B 模型权重，也不复用 Exp03 的已训练 B 模型及成绩。公开初值由公共构模函数重新生成，不读取旧实验保存的 B 公共初始化文件。原实验结果只在全部新训练结束后的对照分析中只读使用。

## 3. 固定输入与公共实现

路径相对于 Alchemy 根目录。

| 输入 | 位置 |
|---|---|
| 玩家 A 微调模型 | `weights/exp/01_train_base/resnet18/c100/seed_42/best.pth` |
| 公开主干权重 | `models/weights.py` 中 ResNet18 定义对应的 `weights/pre_train/` 文件 |
| 作者重要性排序 | `results/exp/02_rank/resnet18/c100/seed_42/rank.tsv` |
| 查询样本索引 | `dataset/splits/c100/seed_42/ratio_0.01/b_indices.txt` |
| 固定查询图片与软标签 | `dataset/queries/resnet18/c100/a_seed_42/query_seed_42/ratio_0.01/probabilities.pth` |
| 选模评测数据 | `dataset/raw/c100/cifar-100-python/test` |

A 为第 69 轮的 checkpoint，官方测试准确率 61.72%。训练开始前复评确认该数值。A、B、查询种子均为 42；B 使用既有的 500 张无增强查询图片与对应 100 类完整概率，不重新查询或抽样，不用真实标签训练 B。

复用根目录 `models/`、`config.py`、`randomness.py`，以及 Exp03、Lab01 的原始输入加载和构模函数。原 Lab02 代码仅复用无结果依赖的组名、参数量统计、优化器、数据加载、训练循环和保存状态等工具；新训练不调用旧基线复用或旧进度加载逻辑。报告仅借用原绘图代码的颜色、数值单元、保存及格式化工具，全部数值来自本次结果。新配置独立保存于本目录 `config.toml`。

## 4. 训练与选模

| 项目 | 固定设置 |
|---|---|
| 模型与任务 | ImageNet 预训练 ResNet18，CIFAR-100，100 类独立随机任务头 |
| 查询输入 | 500 张缓存图片，3×32×32，`ToTensor → Normalize`，无增强 |
| Normalize | mean `(0.4914, 0.4822, 0.4465)`，std `(0.2023, 0.1994, 0.2010)` |
| 标签与损失 | A 的完整 Softmax 概率，temperature=1，Soft Cross Entropy |
| 优化器 | SGD，lr=0.1，momentum=0.5，weight decay=0.0005 |
| 调度器 | StepLR，step size=60，gamma=0.1，第 61 轮起 lr=0.01 |
| 训练长度 | 100 轮，batch size=64，shuffle=True，保留末尾 52 张，共 8 批/轮 |
| 运行设置 | CUDA，FP32，0 个 DataLoader worker，2 个 CPU threads，根配置的确定性设置 |
| 评测 | 每轮全部 10,000 张官方测试图片，batch size=64 |
| 选模 | 第 1～100 轮最高测试准确率，同分保留较晚轮次 |

每组开始通过根目录随机性工具设置相同 B seed；DataLoader 使用同种子的独立生成器。分类头初始化和评测保护训练随机状态，不在每个 batch 或 epoch 重置随机种子。每轮依次训练、完整评测、`scheduler.step()`。

初始准确率单独记录，不参与选模。保留 Best、Best Epoch 与第 100 轮准确率。官方测试集参与选模和组合比较，不能将这些结果称为独立留出测试。

## 5. 功能验证、发散与恢复

正式运行前完成以下必要验证：全部 96 单元的参数与缓冲区来源；16 种组合在真实查询 batch 后冻结状态逐张量不变、允许训练或更新的状态确有变化；BN 计数更新、下采样 BN 覆盖、评测后的模式恢复；四个共享组合在不同 k 下首步损失及完整状态一致。另验证非有限评测批次定位、Best/Last 保存和同分取晚规则。验证文件仅放在 `tests/` 的本次独立临时目录，验证后删除。

出现非有限训练损失或评测输出时记为 `diverged`，记录阶段、轮次、批次与原因，保留此前完整轮次的历史，继续其余组。其他异常直接报错，不误记为数值发散。保持学习率、精度、损失、权重衰减等不变，不增加梯度裁剪或其他修正。

发散组的完整 Best、Best Epoch、Final 留空，不以零值代替。失败前若有有限完整评测，只在摘要与相关权重元数据中记录 `observed_best_accuracy`，不参与完整均值或最佳组合比较。

每组结束保存独立恢复进度，校验配置、源码和输入标识。`--resume` 跳过完成组和已记录发散组；未完成组从同一初值重新运行。完成组保留 Best/Last，发散组仅在存在完整有限评测时保留标记为 `incomplete_best_before_divergence` 的 Best。`all_attempted` 表示所有计划组已有完成或失败结局，不代表全部训练成功。

目录调整后的历史兼容检查复用 `parameter_buffer/compat.py`：只接受明确列出的旧、新路径与源码校验值对应关系，其他配置、输入、环境和源码仍严格核对。旧权重和记录的元数据不重写，新运行保存当前完整源码指纹。全部组已处理时，`--resume` 只读核验后退出，不修改旧进度或结果，也不需要 GPU；重绘图表使用独立 `report.py` 入口。

## 6. 结果组织与图表

结果与权重分别存于 `results/lab/02_buffer/nonbn_bn/resnet18/c100/a_seed_42/b_seed_42/` 和 `weights/lab/02_buffer/nonbn_bn/resnet18/c100/a_seed_42/b_seed_42/`。

| 文件 | 内容 |
|---|---|
| `results.csv` | 96 个单元的策略、共享组、来源、状态、失败位置、Initial/Best/Best Epoch/Final、保护比例和相对本次 All-Shield 的差值 |
| `history.csv` | 每个唯一组实际完成的逐轮记录，包含学习率、损失、测试准确率与耗时 |
| `protection.tsv` | 六个 Top-k 的保护集合、参数量及比例 |
| `summary.json` | 已处理组数、完成与发散状态、输入标识及本次 All-Shield |
| `README.md` | 实验结果及两套状态划分的综合分析 |
| `accuracy_table.md` | 16 行组合 × 六个 Top-k 与 Mean，标记每列最高值及并列 |
| `accuracy_heatmap.png`、`accuracy_heatmap.pdf` | 16×7 带数值热力图，左侧两级标题 Non-BN Parameters / BN |
| `topk_accuracy.png` | 2×2 子图固定非 BN 参数策略，每图四条 BN 曲线，本次 All-Shield 参考线 |
| `mean_accuracy_heatmap.png` | 4×4 完整六点均值矩阵，突出并列最佳组合 |

仅生成上述三张 PNG 及汇总热力图 PDF。PNG 为 300 DPI，PDF 保留矢量文字与色块。布局与原报告一致，英文标题及标签使用 Fine-tuned；表格与结果分析用中文。热力图采用连续 Blues 色阶，高值更深，背景自适应文字颜色。每四行分组，Mean 单独分隔；顺序固定，不按成绩重排。

准确率用百分数，差值用百分点。Mean 只对六个 k 全部完成的组合取等权算术平均；有任一发散则为 N/A。所有最高值、并列与差值按未舍入数值判断，显示时采用两位小数、四舍五入。折线子图共享纵轴范围、颜色、线型及公共图例，不平滑或移动原始观测值。只有 All-Shield 与 TS Joint 两项矩阵基线。

两套实验的跨实验分析优先使用明确的数值配对，不凭各自自适应色阶的颜色深浅推断差异；如需并排图形对比，必须使用统一纵轴或颜色标尺，并保持原实验文件不变。

## 7. 结果分析范围

分析完整微调 BN 的任务能力收益、仅利用微调 BN 与仅利用非 BN 微调参数的差异、完整 BN 冻结与训练的条件效果、两类状态的交互、发散分布的变化、本次最佳组合相对本次 TS Joint 的收益，并列出每个 Top-k 及完整 Mean 的最佳组合。

原参数策略同时控制非 BN 参数与 BN affine。因此，两套实验中初始化及梯度开关一致的理论等价组合，是本次非 BN 策略与完整 BN 策略相同的四个对角组合。训练结束后分别比较这 24 个矩阵单元的初评、Best、Best Epoch、Final、逐轮损失与准确率；共享单元只作为一个唯一训练组统计。运行耗时不作为数值一致性的条件。其他组合不能因中文策略名相似而认定等价。

本实验固定一个种子，不据此宣称统计显著性，不把准确率差解释为可相加的绝对知识量。综合分析只讨论实际观测对 Alchemy 的启发，不新增算法、超参数搜索或后续自动研究。

## 8. 执行边界

补充实验训练期间未修改 `parameter_buffer` 的代码、配置、结果或权重。之后经用户确认，将两套实验整理为并列目录，仅调整位置、导入路径、文档链接及旧进度兼容，不改变实验协议或测量数据。不修改 AutoPaper，不新建分支。正式训练前核对 GPU 与 AutoPaper 状态，训练任务串行使用 GPU；本次已完成的训练运行在 AutoPaper 暂停期间。清理仅处理本次创建的临时文件，保留其他工作区改动及有效实验产物。提交仅包含 Lab02 相关文件。
