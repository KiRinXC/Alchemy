# 研究记忆与新起点

本文件将已有证据交给新的自主研究 Agent。重建的是工作组织方式，研究经验继续保留。核心任务与权限以 `program.md` 为准；这里记录走过的路线、证据适用范围、尚未解决的问题和原始入口。

初始整理依据：当前仓库提交 `9a606108a6bf775f938be24d077a1ad84a935ce3`；旧 AutoResearch 固定快照 `a11009633a0dbf3a8b70d0651447cb58d508fc77`；后续历史机制研究快照 `711e3c2ae102e72adb42a888670a28cd2029f9df`。后两个快照不是当前工作树，不恢复旧框架。本文没有新增训练结果。

## 1. 研究主线与当前判断

玩家 B 拥有完整公共预训练模型、合法暴露的部分任务微调状态和有限查询。目标是利用这些微调状态补足查询数据不足，恢复接近 A 的任务能力。优先理解公共与任务状态的表示和计算关系，形成较好的原生初始化，再通过训练检验价值。

此前探索已经证明若干使用方式可以改善直接混合，但原生单网络仍远低于 A。研究焦点后来多次滑向强公共主干、附加分支和代理指标。新周期应从最有价值的证据重新提出问题，允许放弃旧构造，不预设下一步仍是 BN、岭回归或线性系数的修补。

当前值得继续的理由是：同一份任务参数的效果会随邻接模块、分类头和学习方式改变；弱边际收益不是任务状态没有信息的判据。与此同时，这种解释本身不是恢复方法。新 Agent 必须把它转成能执行、能与竞争解释区分的方法与实验。

## 2. 先分清实验体系

| 体系 | 目的与主要口径 | 读取方式 |
|---|---|---|
| 当前 Exp03、Lab01 | 作者 Top-k 基线、头与优化配置对照；标准 B 为温度 1、无增强、800 步 | 当前仓库文件 |
| 当前 `lab/02_buffer` | 已知参数与 BN 缓冲的来源和训练方式独立展开 | 当前提交 `9a606108` |
| 旧 AutoResearch R1–R7 | 多路线自主探索；后期原生配方采用温度 4、裁剪/翻转、800 步 | 固定快照 `a1100963` |
| 历史机制 Lab02–09 | 计算兼容、统计响应、条件价值等专门实验；按各自协议解释 | 固定快照 `711e3c2` |

新 `lab/02_buffer`、历史 `lab/02_coadaptation` 和旧 `lab/02_autoresearch` 是三套不同实验。R7 也不等于历史 Lab07。当前标准 Top-12 Joint 的 Best/末态为 **18.80%/18.71%**；旧增强温度 4 条件下，直接混合 H 为 **28.68%/28.52%**。不能把两个口径间的差当作某种初始化收益。[当前协议][exp03] [旧 R7 配方][ar-r7]

## 3. 最新 Lab02_buffer：哪些状态实际进入了学习

### 3.1 实际干预与完成情况

新实验在 Top-10～15，独立改变：

- 未受保护 Parameters，包括 BN affine：公共/任务初值 × 冻结/训练。
- BN buffers：公共/任务初值 × 固定/更新。

受保护位置始终取 B 公共初值并训练，任务头独立初始化。固定 A、查询、B seed 42、500 对、温度 1、无增强和原 800 步规则。16 种组合在六个 k 下形成 96 个展示单元；四种“全部参数公共初始化并训练”策略跨 k 共享，实际只有 **76 个唯一组**。其中 13 组复用 Exp03，新增 46 组完成、17 组发散；总计 59 完成、17 发散。逐轮记录 5,914 条，共享单元不能当作独立重复。[协议][buffer-protocol] [结果][buffer-report]

### 3.2 最有决策价值的发现

**普通 BN 更新模式没有使用初始 running buffers 来进行训练归一化。** 本次对记录的核对显示，只替换公共/任务缓冲初值的 19 对唯一更新组，各自 100 轮的 `train_loss` 记录完全相同；Best、Best Epoch 和末态相同，早期测试准确率有差异。实现调用 `model.train()`，仅冻结缓冲的策略另将 BN 置于评估模式。[实现][buffer-code] [逐轮记录][buffer-history]

这与标准 BN 的计算一致：训练前向使用当前 batch 的均值与方差，运行统计在后台更新，评估前向才使用运行统计。因此，把任务缓冲装入模型后照常训练，并没有让该历史初值指导参数梯度。新方法若利用这份历史状态，需要明确其进入构造目标、约束、前向或学习规则的位置。[PyTorch 2.1 BN 定义][bn-doc]

固定缓冲会让历史统计进入前向，但也把归一化从 batch 统计切换到固定统计，改变梯度与数值条件。其效果不能只命名为“保留历史信息”。38 个更新 BN 唯一组全部完成；38 个固定 BN 组中 17 个在原超参数下出现非有限损失。该现象描述这个训练条件，不是函数类无法学习。[结果][buffer-report]

| 当前标准方案 | Top-10 Best / 末态 | Top-12 Best / 末态 |
|---|---:|---:|
| All-Shield，全部公共状态训练、BN 更新 | 17.71 / 17.58 | 17.71 / 17.58 |
| Freeze，已知任务参数固定、BN 更新 | 21.43 / 21.33 | 17.91 / 17.87 |
| Joint，已知任务参数训练、BN 更新 | 21.78 / 21.73 | 18.80 / 18.71 |
| 已知公共参数固定、公共 BN 固定 | 19.35 / 19.28 | 18.00 / 17.94 |

数字单位为百分数。更新 BN 的行中，两种缓冲初值给出相同选模指标。Top-12 没有出现优于 Joint 的新策略。[原始单元数据][buffer-csv]

### 3.3 对条件价值的直接补充

在 Top-13、已知参数冻结时，将其公共来源换成任务来源：公共 BN 固定背景下 Best **19.45→14.91，下降 4.54 点**；公共 BN 更新背景下 **16.38→18.29，提高 1.91 点**。同一参数来源替换因计算条件改变而变号。[总表][buffer-table]

应继承的判断：任务状态能否被利用，取决于它被嵌入什么计算与学习过程。下一步不需要再盲扫同一张 4×4 表，而应选择一种有具体解释的信息利用路径。

## 4. 已有最强正向证据

### 4.1 分类头改变同一批微调卷积的学习价值

当前 Lab01 中，把 Top-12 仍可见的五个主路径卷积一起换回公共值，即比较 Top-12 与 Top-17：独立 B 头下 Best 代价为 **0.21 点**；换成 A 微调前随机头后为 **2.64 点**。对应末态代价为 0.16 和 2.47 点。单独 Top-12 换头的 Best 是 18.80→22.46。[当前原始数据][lab01-data] [条件价值分析][conditional]

A 的初始头不是本项目 B 的合法输入，这些换头结果属于初始化诊断。它支持研究头、主干与有限训练的相互作用；不能将 A 头视为可用补丁，也不能从这些实验推导 B 的性能上界。当前 Lab01 说明中的概括性结论应以这里的实际比较范围解释。

### 4.2 相邻两个卷积具有明显的组合效应

历史 Lab08 固定 H8 背景，改变 `layer3.0.conv1` 和同块 `conv2` 的来源。第 100 轮如下，单位为百分数：

| conv1 来源 / conv2 来源 | 公共 | 任务 |
|---|---:|---:|
| 公共 | 20.15 | 22.42 |
| 任务 | 21.72 | 30.50 |

四角差分为 **+6.51 点**，第 5 轮已达到 +5.25 点。这是有限训练中参数来源的条件效应，不是两个张量各自知识量的分解。该较低保护场景属于机制分析；Top-12 同时保护这两个卷积，不得把其任务值或实验训练产物移交给 Top-12 B。[历史 Lab08][lab08]

历史 Lab09 另将 Top-12 改为 Top-10，释放 `layer3.0.conv2` 与 `layer4.0.conv1`：三种子 Joint 平均末态 **18.820→22.117，提高 3.297 点**。新增任务参数确实能被基本训练利用，但旧总体响应约束与固定更新旁路没有稳定额外增益。[历史 Lab09][lab09]

### 4.3 工作条件与逐图对应关系

历史 Lab02 的分析者前向保留真实 A 头。完整任务权重配公共 BN 缓冲为 **1.04%**，配任务 BN 为 **61.72%**。这揭示计算状态的兼容性；某些混合组合存在巨大尺度异常，不能将异常基点产生的交互幅度直接解释为知识量。[历史 Lab02][lab02]

历史 Lab03 将整张内部特征分配给另一张图，无条件联合分布和所有总体矩保持不变，按原输入标签计算却从 **61.72% 降至 0.95%**；按特征来源图还原则恢复。任务功能需要输入与内部响应的对应关系，仅恢复分布不是充分目标。[历史 Lab03][lab03]

## 5. 七轮 AutoResearch 已经走过的路线

### 5.1 R1–R3：强公共表示与任务来源分支

| 轮次 | 实际尝试 | 核心结果和经验 |
|---|---|---|
| R1，20 次预算 | 温度与增强、已知权重/BN 矩约束、输入 32→128、单/多视图岭读出、公共主路微调、交叉拟合残差蒸馏 | T0019 45.40%。公共大尺度主干已贡献主要能力，需要同构来源对照定位任务状态 |
| R2，20 次 | 卷积/BN 来源四格、γ/β 拆分、每层五个 BN 仿射统计量传输、深度错配、双尺度与折外残差 | T0039 46.92%，同构全公共 T0040 45.67%，来源差 1.25 点；100 个分层统计量有可测价值 |
| R3，20 次 | 缺失支路均值填充、逐图隐状态反解、卷积谱、历史矩选择增强、局部词典、分层测量、专属折外残差 | T0058 48.10%，同构全公共 T0059 47.70%，来源差 0.40 点；100 对下来源差为 0.98 点 |

R3 有过方法广度，但大部分方法仍依附强公共输出体系。**48.10% 不能被解释为任务参数贡献了约 30 点。** 单看最高绝对分数掩盖了来源贡献。[R1–R3 记录][ar-findings]

这些轮次留下的具体负结果包括：自由隐变量可以较好拟合已知查询，却难以变成新图像可执行的共享模型；任务卷积的谱能预测同张量中被遮住的通道，却没有带来有效的优化方向；历史矩选择视图仍不及在线裁剪；附加真实任务末块或局部测量不总是优于公共来源。这些是相应使用方式的结果，不是参数信息上界。

### 5.2 R4–R7：原生网络的过渡与初始化

| 轮次 | 实际尝试 | 主要结果 |
|---|---|---|
| R4，42 次 | 沿前向顺序，用公共逐图方向、混合前缀和任务 BN 历史矩拟合 11 个缺失卷积；函数/范数、相邻算子、早晚接口、配对与网格干预 | 原生 T0081 末态 30.15%，同条件 H 为 28.52% |
| R5，42 次 | 为 9 个可见卷积及 20 个 BN 拟合真实微调位移系数；原图/镜像一致性；与缺失桥组合 | T0118 最佳/末态 29.89%；T0135 最佳 30.22%、末态 29.98%；统一一个系数较弱 |
| R6，100 次 | 相邻尺度、伪缺失预测、真实后缀 Jacobian 加权、低秩方向、接口重校准、可微岭读出、短程学习目标、BN 幅值/方向及差异学习率 | T0242 末态 31.02%；完整配对 T0208 30.96%；联合训练 T0228 31.31% |
| R7，79 次正式调用，77 完成 | 缺失桥和位移拟合后添加 BN 径向过渡；缓冲替换时序、目标/前缀拆分、错配、普通增益及等函数重参数化 | 默认 T0264 末态 31.43%；联合 T0279 31.51%；普通增益联合 31.50% |

[R4][ar-r4] · [R5][ar-r5] · [R6][ar-r6] · [R7][ar-r7]

**线性过渡已使用。** R5 的核心是：

$$
\theta_\ell^{\mathrm{init}}
=P_\ell+\lambda_\ell(\theta_\ell^{\mathrm{task}}-P_\ell).
$$

R6/R7 继续使用模块系数；部分系数大于 1，包含沿已知方向外推。系数少不等于只利用少量标量信息，完整任务位移张量仍参与构造。新 Agent 不应把首次引入线性插值当作创新，也不必排除它作为对照或组成部分。

这条原生路线最值得继承的证据：

1. **BN 仿射有很大的条件作用。** R7 默认构造前换公共卷积、BN affine、buffers，末态分别下降 0.88、6.18、1.14 点；这些差值不能相加。
2. **任务缓冲能经参数构造发挥作用。** T0264 构造前换公共 buffers 降至 30.29%；构造后才换则仍为 31.43%。这与新 Lab02 的“普通训练不使用历史初始 buffers”相互补充：利用发生在构造阶段。
3. **代理误差与可学习性不是同一指标。** 出现过局部误差或短程学习目标改善、完整 800 步结果反而变差；初始低准确率也不表示初始化没有后续价值。
4. **竞争解释必须保留。** 径向联合 31.51% 与普通增益 31.50% 不足以支持独占性的径向机制叙事。
5. **伪缺失要避免信息回流。** 遮住的值及其派生量必须在构造前移除；张量内部的可预测性不等于跨真实缺口的功能预测。

R7 后另有一次严格伪缺失后续。用户历史交付称两类模型在两个位置未通过功能预测对照，因此新增正式调用 **0/21**，保留 T0264/T0279。**这一条仅来自用户交付，本次未取得固定提交的原始报告**；不为其编造来源或补充未核实数字。旧余额不迁入 autopaper。

## 6. 已结束路线的实际含义

| 已做路线 | 实际负结果 | 它没有测量什么 |
|---|---|---|
| 单接口固定无条件总体响应，历史 Lab04–05 | 用 A 在查询池上的准确总体目标替代历史目标，三种子 Oracle-total 平均末态仍比 Joint 低 0.3233 点 | 只提供 64 个总体读数，未检验完整逐图 A 特征蒸馏或全部状态约束 |
| 固定末层关系读出，历史 Lab06 | `1+cos` 核在非负单位化特征上位于 [1,2]，每次平均另一折 250 个概率；任务来源弱于公共来源，预测随图变化很小 | 不是最大可解码能力或训练恢复上界，读出本身有很强平滑 |
| 固定 Stem 更新旁路，历史 Lab07 | 三种子 Update 相对 Joint 末态差 −0.40、−0.42、+0.15 点，没有稳定来源收益 | 只检验固定原图特征到 layer2 的特定旁路，没有检验所有更新信息 |
| 原生缺失桥＋位移系数＋径向增益 | 配对改善存在，后几轮提升逐渐变小 | 既不是信息不足的证明，也不是下一轮必须继续微调这些部件的理由 |

[历史 Lab05][lab05] · [历史 Lab06][lab06] · [历史 Lab07][lab07]

重访一条路线时写清改变了哪个关键假设、观测或计算关系。无需先证明成功；也不要仅换优化器名称、损失名称或更密的超参数网格就声称方向扩展。

## 7. 从计算和学习过程重新提问

以下是工作假设和研究入口，尚不是新方法结论。Agent 可自主排序、修改或替换。

### 7.1 部分算子需要相容的上下游

Top-12 下多个早期主路径卷积和任务头缺失；可见的晚期算子不能直接视为完整的任务特征提取器。前向中输入分布、通道对应、BN 仿射、ReLU 门控与残差相加共同决定功能。单个权重的矩阵秩、范数或谱无法单独确定这种计算关系。[结构][network] [保护规则][exp03]

应区分三类问题：可由坐标/尺度改变修复的不兼容；真正缺少的类别相关方向；有限查询和优化条件导致的不可利用。可逆矩阵变换也不是任意可用的等函数变换，必须处理非线性与残差分支的兼容关系。不能只看两个特征的 CKA 或矩距离，就认定已经找到可训练的过渡。

### 7.2 任务头也改变主干所收到的学习信号

在温度 1 的软交叉熵中，若线性头为 C、特征为 h，梯度包含 `Cᵀ(p_B−q_A)`。因此头并非仅负责最终读出，也影响早期主干如何学习。Lab01 与 Lab08 的正向证据值得从学习过程研究，而不是只分析初始前向输出。

同样函数的不同参数分解也可能具有不同优化动态。深线性模型可以提供可计算的简化情景，但真实 ResNet 的 BN、ReLU、动量和有限步数需要单独处理。**既有 Joint 已经通过已知卷积的 Jacobian 传播梯度**；仅提出“利用已知参数反向传播”不是新增机制。[深线性优化原文][deep-linear]

### 7.3 参数同时是算子和训练过程留下的观测

一种开放建模方式是把多个可见参数视为同一训练过程的部分终点：

$$
\theta_A=\mathcal T_S(P,C_{A,0},D_A,\xi_A),\qquad E=M\theta_A.
$$

S 表示公开训练规则，M 表示合法可见位置；私有数据、A 初始头和真实训练轨迹仍未知。这一写法提醒我们，分散的状态可能受共同数据和优化历史约束。可研究哪些低维结构能从合法输入得到，是否能构造支持学习的替代分布、联合算子或参数先验。

这里没有宣称可识别性、可计算性或性能已成立。终点位移不等于单步梯度；套用单步反演或仅提出一个匹配目标并不解决问题。过去的任务学习理论文档也讨论过这些思路，应读后推进具体可检验形式，而非重新命名为发现。[历史理论][learning-theory] [参数理论][finetuning-theory]

### 7.4 可选的瓶颈定位

若当前问题需要，可以由分析者检查“已有正确任务特征时，原 500 对概率能否学到足够好的读出”，从而区分表示恢复与读出/覆盖瓶颈。该项在目前核实的记录中没有完成，不能当作已知事实。它只是可选诊断：不预先要求所有新候选通过；真实 A 特征、头与其派生目标不能进入 B。

### 7.5 新方法的判断

优先回答同条件下 `F(H)−H`，并检查从构造前替换来源得到的 `F(P)`。`F(H)−F(P)` 是来源条件收益，仍共享相同查询概率；`F(P)` 变差也会扩大这个差，不能只优化来源差数字。具体配对和训练口径见 `program.md`。

主要候选出现后，再围绕结论需要补重复种子、较小查询集或其他保护范围。过去多数成绩在同一官方测试集上选过阶段和方法，继续如实标注，不将其改名为独立测试。

## 8. 文献入口与适用前提

这些是已有原始资料入口，不是强制算法菜单。Agent 应沿实际问题继续调查，核查原文与信息需求。

| 资料 | 可以帮助的问题 | 使用时的关键前提 |
|---|---|---|
| [Revisiting Model Stitching][stitching] | 可组合的表示与功能测量，为何 CKA 不能替代可执行拼接 | 论文通常能执行两个完整模型，本项目只掌握部分任务状态 |
| [Fine-Tuning can Distort Pretrained Features][lpft] | 头和特征共同学习、先读出后微调的动力学 | 其主要问题是分布外泛化，不能直接移用其实验结论解释 Alchemy |
| [Implicit Acceleration by Overparameterization][deep-linear] | 参数分解如何改变函数空间中的学习过程 | 理论主要在深线性模型，不等同于含 BN 的 ResNet |
| [Reconstruction Attacks with NTK and Dataset Distillation][ntk] | 训练终点与训练信息、重构数据对再学习的作用 | 无限宽理论和两层网络实验不提供本场景的现成恢复保证 |

原论文、数学资料和公开实现可使用仓库已有科研 Skills；未发表的查询、权重和实验细节不放进外部检索请求。下载与临时阅读文件留在 `autopaper/.local/`，长期保存的必要材料按本目录组织。

## 9. 决策记录

### 项目建立

- 保留历史经验，重新建立自主研究流程；没有恢复旧运行器或生成新成绩。
- 将最新 BN 路径证据与此前“构造前/后替换缓冲”的时序证据结合，区分状态存在和状态被利用。
- 主 Agent 自行选择下一问题；没有把某算法、伪缺失门槛或论文清单设成固定路线。
- 首个实际假设、实验与后续判断在运行后追加到这里，并在 `state.md` 保持最新恢复入口。

## 来源索引

**当前提交已核对的来源：**

- [Exp03 协议][exp03]
- [Lab01 原始结果表][lab01-data]
- [Lab02_buffer 协议][buffer-protocol]、[实现][buffer-code]、[结果分析][buffer-report]、[单元数据][buffer-csv]、[逐轮记录][buffer-history]

**固定历史提交可查的来源：** R1–R3 findings、R4–R7 报告、历史 Lab02/03/05/06/07/08/09 与理论文档均在下列固定链接。历史报告或归档核对不等于重新运行或跨设备逐位复现。

**仅用户历史交付：** R7 后严格伪缺失后续的“0/21 正式调用”记录。除该条明确标注的摘要外，不推断缺失原始材料的内容。

[exp03]: https://github.com/KiRinXC/Alchemy/blob/9a606108a6bf775f938be24d077a1ad84a935ce3/exp/03_topk/protocol.md
[lab01-data]: https://github.com/KiRinXC/Alchemy/blob/9a606108a6bf775f938be24d077a1ad84a935ce3/results/lab/01_basecheck/resnet18/c100/a_seed_42/b_seed_42/accuracy.tsv
[buffer-protocol]: https://github.com/KiRinXC/Alchemy/blob/9a606108a6bf775f938be24d077a1ad84a935ce3/lab/02_buffer/protocol.md
[buffer-code]: https://github.com/KiRinXC/Alchemy/blob/9a606108a6bf775f938be24d077a1ad84a935ce3/lab/02_buffer/train.py
[buffer-report]: https://github.com/KiRinXC/Alchemy/blob/9a606108a6bf775f938be24d077a1ad84a935ce3/results/lab/02_buffer/resnet18/c100/a_seed_42/b_seed_42/README.md
[buffer-table]: https://github.com/KiRinXC/Alchemy/blob/9a606108a6bf775f938be24d077a1ad84a935ce3/results/lab/02_buffer/resnet18/c100/a_seed_42/b_seed_42/accuracy_table.md
[buffer-csv]: https://github.com/KiRinXC/Alchemy/blob/9a606108a6bf775f938be24d077a1ad84a935ce3/results/lab/02_buffer/resnet18/c100/a_seed_42/b_seed_42/results.csv
[buffer-history]: https://github.com/KiRinXC/Alchemy/blob/9a606108a6bf775f938be24d077a1ad84a935ce3/results/lab/02_buffer/resnet18/c100/a_seed_42/b_seed_42/history.csv
[network]: https://github.com/KiRinXC/Alchemy/blob/9a606108a6bf775f938be24d077a1ad84a935ce3/docs/networks/resnet18+c100.md
[ar-findings]: https://github.com/KiRinXC/Alchemy/blob/a11009633a0dbf3a8b70d0651447cb58d508fc77/results/lab/02_autoresearch/findings.md
[ar-r4]: https://github.com/KiRinXC/Alchemy/blob/a11009633a0dbf3a8b70d0651447cb58d508fc77/results/lab/02_autoresearch/round4-report.md
[ar-r5]: https://github.com/KiRinXC/Alchemy/blob/a11009633a0dbf3a8b70d0651447cb58d508fc77/results/lab/02_autoresearch/round5-report.md
[ar-r6]: https://github.com/KiRinXC/Alchemy/blob/a11009633a0dbf3a8b70d0651447cb58d508fc77/results/lab/02_autoresearch/round6-report.md
[ar-r7]: https://github.com/KiRinXC/Alchemy/blob/a11009633a0dbf3a8b70d0651447cb58d508fc77/results/lab/02_autoresearch/round7-report.md
[conditional]: https://github.com/KiRinXC/Alchemy/blob/711e3c2ae102e72adb42a888670a28cd2029f9df/docs/conditional-parameter-value.md
[lab02]: https://github.com/KiRinXC/Alchemy/blob/711e3c2ae102e72adb42a888670a28cd2029f9df/results/lab/02_coadaptation/resnet18/c100/a_seed_42/top_12/report.md
[lab03]: https://github.com/KiRinXC/Alchemy/blob/711e3c2ae102e72adb42a888670a28cd2029f9df/results/lab/03_response_constraint/resnet18/c100/a_seed_42/top_12/report.md
[lab05]: https://github.com/KiRinXC/Alchemy/blob/711e3c2ae102e72adb42a888670a28cd2029f9df/results/lab/05_oracle_total/resnet18/c100/a_seed_42/top_12/report.md
[lab06]: https://github.com/KiRinXC/Alchemy/blob/711e3c2ae102e72adb42a888670a28cd2029f9df/results/lab/06_task_relation/resnet18/c100/a_seed_42/top_12/report.md
[lab07]: https://github.com/KiRinXC/Alchemy/blob/711e3c2ae102e72adb42a888670a28cd2029f9df/results/lab/07_update_bypass/resnet18/c100/a_seed_42/top_12/report.md
[lab08]: https://github.com/KiRinXC/Alchemy/blob/711e3c2ae102e72adb42a888670a28cd2029f9df/results/lab/08_conditional_value/resnet18/c100/a_seed_42/b_seed_42/report.md
[lab09]: https://github.com/KiRinXC/Alchemy/blob/711e3c2ae102e72adb42a888670a28cd2029f9df/results/lab/09_top10_comparison/resnet18/c100/a_seed_42/report.md
[learning-theory]: https://github.com/KiRinXC/Alchemy/blob/711e3c2ae102e72adb42a888670a28cd2029f9df/docs/task-learning-theory.md
[finetuning-theory]: https://github.com/KiRinXC/Alchemy/blob/711e3c2ae102e72adb42a888670a28cd2029f9df/docs/finetuning-theory.md
[bn-doc]: https://docs.pytorch.org/docs/2.1/generated/torch.nn.BatchNorm2d.html
[stitching]: https://arxiv.org/abs/2106.07682
[lpft]: https://arxiv.org/abs/2202.10054
[deep-linear]: https://proceedings.mlr.press/v80/arora18a.html
[ntk]: https://arxiv.org/abs/2302.01428
