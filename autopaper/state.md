# 当前研究状态

## E6 与本地 TensorShield 硬标签验证 · 2026-12-05

**E0078 已完成。** 36/36 条从头训练的硬 CE 轨迹均达到 4,000 步，108 个端点权重已保存。按留出图选配方后，Top-10 的黑盒 B 为 14.67%、公开权重 B 为 17.37%，E6 分别为 15.02%、17.61%。公开权重收益分别是 +2.71、+2.59 点。跨方案配对差为 ΔB −0.24 ± 0.81 点、ΔG +0.12 ± 1.10 点。硬接口的六次公开组选择均保留公开模型；软接口扩展到每组 6 候选后，12 次组内选择均保留原软配方。本轮固定矩阵、终评和分析已交付。[实验报告](experiments/E0078/report.md) · [正式计数](experiments/E0078/results/official_report.json) · [独立复核](experiments/E0078/review.md)

本轮按用户指定工作量在单张本地 GPU 上运行 E0078。固定原 A 与 E6，各自制备同一 500 图上的硬类别，含各自黑盒的四个条件共 36 条全新 4,000 步 B 轨迹。完成硬、软扩展留出选择后统一终评。本轮实际计算独立记账，续跑入口为 `cd autopaper && ../.venv/bin/python -B -u experiments/E0078/run_matrix.py`。[协议](experiments/E0078/protocol.md)

14:43 启动。四组同图同划分，E0 与 E6 在拟合图上有 16 张、留出图上有 4 张回答不同。15:09 完成种子 42 的 12 条全轨迹，累计 1,560.47 GPU 进程秒；黑盒、公开权重的最优留出一致张数在 E0 为 18、21，在 E6 为 16、23。随后运行种子 1 和 2。[制备记录](experiments/E0078/results/release_sources.json) · [调度计时](experiments/E0078/results/timing.csv)

16:04 先后锁定硬选择和软扩展选择，16:06 完成终评复核与联表。B 训练用 4,843.65 GPU 秒、官方评分用 66.02 GPU 秒，本轮总计 4,909.67 GPU 秒。独立 CPU 工序为 50.49 秒。全部 42 个正式进程正常退出。已清理临时图表预览和本轮调度锁，保留正式权重、原始曲线、日志和可复现清单。[组内主表](experiments/E0078/results/hard_main_table.csv) · [软硬参照](experiments/E0078/results/soft_hard_reference.csv)

## E7 与 FC-only 直接恢复 · 2026-12-05

**本轮两项已完成。** E7 A 固定第 100 轮，18/18 条 B 轨迹均到达 4,000 步。E0077 完成两份确定性分类头、12 个拟合候选记录和 6 个组合选择。全部 28 个正式调度进程退出 0。两项新增 GPU 墙钟合计 **4,498.26 秒（1 小时 14 分 58 秒）**，独立 CPU 调度合计 38.23 秒。用户指定的两项验证及汇总已全部交付，本轮结束。[综合报告](validation_E0076_E0077.md) · [独立复核](experiments/E0076/review.md)

上一轮三项固定验证已结束。用户指定本轮新增 1 个 A × 100 轮、18 条 B × 4,000 步、2 份教师各 6 个固定岭系数和对应终评。沿用一张本机 GPU、同一 500 张查询图和 400/100 划分。新工序单列实际墙钟。E7 初始状态与 E6 保存初值的摘要均为 `2f2098111980967b65bfbac3dfe7a0b1418687665dce70121da1bc9c5018790e`。北京时间 11:11 启动 E7 正式训练。复现或续跑从 autopaper/ 执行 `../.venv/bin/python -B -u experiments/E0076/run_matrix.py`。[E0076](experiments/E0076/protocol.md) · [E0077](experiments/E0077/protocol.md)


E7 于 11:56 完成第 100 轮，训练进程 2,669.83 GPU 秒，独立 CPU 核验 3.48 秒。100 个 BN 状态张量与起点逐位相同，20 个卷积与分类头的权重和偏置都有实际更新。用 4.57 GPU 秒生成 E7 的 500 份回答及两种过滤包，概率全部严格为正，最低约 1.02e−37。[E7 训练记录](experiments/E0076/results/a/E7/summary.json)

E0076 的 18 条 B 共 1,773.30 GPU 秒，E7 与它们的统一官方终评用时 41.14 GPU 秒。本阶段总计 4,488.84 GPU 秒。E7 合法 A 为 59.64%，黑盒 B 21.25%，公开卷积 B 34.03%，配对 G 为 +12.79 点。E7−E6 的 B/G 差为 +6.64/+6.87 点；允许回退时为 +8.50/+8.73 点。E0077 岭求解 3.52 GPU 秒、官方评测 5.90 GPU 秒；两份模型均由留出图选 λ=0。原 A 对应 B 认对 6,192/10,000 张，E5 对应 B 认对 5,983 张。两份分类头从公开特征重放后与原生模型逐位一致。已核验两张正式 PDF、全部主表与来源引用，清理本轮临时渲染图、已释放的矩阵锁和空 CUDA 缓存。没有残留中断权重或下载临时文件。[E0076 计时](experiments/E0076/results/timing.csv) · [E0077 计时](experiments/E0077/results/timing.csv)

## 三项固定验证 · 2026-12-05

**已完成三个预定实验。** 306/306 个 B 记录与 25 个 A/诊断记录均完成。新增实际 GPU 墙钟 **30,852.28 秒（8 小时 34 分 12 秒）**，独立 CPU 调度 771.71 秒。历史第二周期 27,120.96 秒与本次相加为 57,973.24 秒。用户明确批准的固定矩阵已经跑齐，本轮在此结束。[综合报告](validation_E0073_E0075.md) · [逐种子配对对照](experiments/E0075/results/contrasts.csv)

用户授权超过旧 8 GPU 小时上限，按固定矩阵完成并记录实际用时。开跑前第二周期累计 27,120.96 GPU 秒，旧额度剩余 1,679.04 秒。新增核算以本机串行 GPU 进程的完整墙钟为单位，包括进程内读写和核验。独立 CPU 工序单列。E0073 使用现有两个 A；E0074 只新增四个 A；E0075 复用两个 A。只用 400 张拟合图训练 B、100 张查询留出图选方法和统一预算，各阶段在该阶段端点锁定后才进入官方评测。

已核对 E0062 的温度重加权、乘 36 的软交叉熵和 SGD 时间表，并核对 24 个 E0072/E0071 的历史 B 前缀。重构 A、公开卷积、seed 42 的双符号 B 已从 1,000 步续至 4,000 步。三项实验的可续跑入口为 `cd autopaper && ../.venv/bin/python -B -u experiments/E0073/run_matrix.py`。每次正式调用的完整输出保存在对应实验 logs/，results/timing.csv 分列实际进程秒数和运行状态。[E0073](experiments/E0073/protocol.md) · [E0074](experiments/E0074/protocol.md) · [E0075](experiments/E0075/protocol.md)


E0073 的 36 条 B 轨迹全部完成，共 2,897.07 GPU 秒。CPU 锁清单用时 102.96 秒，108 个 B 端点和两个 A 全部齐备。三个预算的 12 组最优留出一致计数之和依序为 328、375、384。后两项统一采用 4,000 步，保留 Joint、Strong、KD-T6。这一决定先于本轮官方测试集读取。[锁定决策](experiments/E0073/results/decision.json)

E0073 正式评估 110 项，耗时 258.63 GPU 秒。包括训练的本阶段 GPU 总用时为 **3,155.70 秒**。原 A / Top-10 和重构 A / 隐藏 BN、FC 的 4,000 步留出选法得分分别为 36.41% 和 33.65%，各自黑盒为 22.13% 和 21.64%。全部 12 个历史端点重测正确张数吻合。[三种子汇总](experiments/E0073/results/summary.csv) · [综合报告](validation_E0073_E0075.md)

E0074 的 E2（仅正常 CE）及 E3（加剥离熵）均固定训练至第 100 轮，完整 GPU 进程分别为 2,616.61、4,318.78 秒。CPU 核验两组共用同一 E1 初值、全部 100 个 BN 状态逐位冻结，20 个卷积和分类头均更新。最后一轮训练图的剥离输出熵分别为 3.3519、4.5985，均匀 100 类为 4.6052。E4 从同一 E1 开始训练。[实际进程用时](experiments/E0074/results/timing.csv)

E4（加特征关系）和 E6（从原 A 起步、启用完整损失）也完成第 100 轮，分别耗时 4,327.31、4,336.50 GPU 秒。四份新 A 共用 **15,599.20 GPU 秒**。四组均通过完整训练日志、起点、每轮学习率与冻结状态检查；每份末态的 100 个 BN 张量逐位保持初值，所有 20 个卷积和 2 个 FC 张量均发生变化。四个新 A 及 E1 单独制备查询，E0 和 E5 经核验复用各自缓存。随后的 B 按每份 A × 黑盒或公开卷积 × 三种方法 × 三种子执行。[A 的实际结果](experiments/E0074/results/a/)

E0074 的 126 个 B 端点和 21 个 A/剥离/探针端点齐全。99 条 B 轨迹实际训练，另 27 个端点与 E0073 同条件，重新评分后正确张数全部一致。官方终评完整进程 282.38 GPU 秒，加上 A、制备、探针及 B 训练，E0074 实际 **25,135.35 GPU 秒**。仅 CE 的 E2 与完整方案 E5 的公开卷积 B 为 33.76% 和 33.65%；同一完整损失从原 A 出发的 E6 组内 B 27.39%，对应黑盒 21.48%。[完整消融结果](experiments/E0074/results/summary.csv) · [分组图](experiments/E0074/results/ablation_comparison.pdf)

E0075 全部 72 个 B 端点与两份 A 核验完成。27 条实际训练轨迹、45 个同条件复用端点，全部复用权重的官方正确张数一致。本阶段用时 2,561.23 GPU 秒、277.53 CPU 秒。FC-only 在原 A / 重构 A 对应 59.54% / 46.73%，额外隐藏 BN 分别降低 10.47 / 13.08 点。重构 A / Top-10 上，允许 B 回退时三个种子都选择了黑盒，三种子平均 21.64%。七张正式图可读，逐种子原始表、汇总和交互附表齐全。清理了 3 张临时制图检查图、已结束的单例锁和空 CUDA 缓存；三个新实验没有遗留临时权重、滚动断点或失败记录。E0071/E0072 既有文件保持原样。[保护对象数据](experiments/E0075/results/summary.csv) · [计时](experiments/E0075/results/timing.csv)

## 黑盒与本地 TensorShield 同条件补测 · 2026-12-05

E0072 接续 **3,046.94 GPU 秒**。已固定两份已有 A、两份已有查询、同一 400/100 划分，以及黑盒、本地 Top-10 和只公开 20 个卷积三种输入。比较两套完整防御，同时在每份 A 内交叉遮罩以隔离发布权重的影响。B seed 42、1、2，常规 MSE、软交叉熵及双符号冻结/解冻共四个端点。官方终评前只用 100 图挑选配方。复用 E0071 已有的 9 个同配方端点，其余由本轮正式训练。[E0072 协议](experiments/E0072/protocol.md)

CPU 制备已核验六个独立包。每份黑盒包都含零个 A 状态张量，Top-10 包含 11 个卷积与 100 个 BN 状态张量，只公开卷积的包含 20 个卷积。原、新两份缓存均为全正概率，500 张图及行号一致。自北京时间 00:16 起，在一张 RTX 4060 上依次运行每个种子的六个条件。计时日志为 `.local/E0072_<教师>_<可见性>_s<种子>_timed.log`。按相同入口可从对应组最近一次已写入的权重恢复。

18 个训练进程均退出 0，共计 **1,140.47 GPU 秒**。48 条新训练曲线对应 63 个新增固定端点，加上 E0071 复用的 9 个端点，18 个教师、发布方式和种子组合都具备相同的四个候选。授予 B 黑盒回退的选择范围在官方集加载前固定。

CPU 已锁定 72 个 B 端点和两个 A，清单指纹为 `ea127087d01283106ce6448293177e3d9872f51956cbf766f335627bb0f03853`。原 A/Top-10 三次均选中常规 MSE，新 A/隐藏 BN、FC 按 seed 42、1、2 依次选中双符号 1,000、800、1,000 步。新 A 纯黑盒依次选中常规 MSE、常规 MSE、双符号 1,000 步。上述选择均依据 100 张查询留出图。[锁定记录](experiments/E0072/results/official_manifest.json)

CUDA 重放全部 72 个端点的查询留出分数用时 **84.05 GPU 秒**，与训练记录的正确类别一致数和均方误差逐项相等。CPU 使用相同权重独立判分，18 项方法选择都相同。统一终评耗时 **143.38 GPU 秒**，官方 10,000 张图上两个 A 的准确率为 61.72% 和 59.88%。E0071 新 A 及九个 B 端点的正确张数全部复现。终评后禁用 CUDA 再次核验了整份报告。独立审阅从 74 行正确数和预锁选择复算了三种子汇总、两份 A 各自的黑盒及交叉遮罩差。[留出核验](experiments/E0072/results/holdout_verification.json) · [官方终评](experiments/E0072/results/official_report.json)

按留出选方法，原 A 的黑盒为 **21.36%**，本地 Top-10 为 **37.86%**。新 A 的黑盒为 **14.29%**，实际保护 BN 和 FC 时为 **20.38%**，固定强 B 解冻到 1,000 步为 **22.26%**。两套实际方案给 B 的公开权重相对各自黑盒带来的额外分类收益分别为 **16.49 和 6.09 个百分点**。用户指定的黑盒和同条件比较均已完成。[结果分析](research.md#16-新-a-的黑盒成绩与本地-tensorshield-的同条件比较)

本轮 20 个 GPU 进程均退出 0，合计 **1,367.90 GPU 秒**，按项目约定计完整进程墙钟。第二周期累计 **27,120.96 / 28,800 秒**，余额 **1,679.04 秒**。已清理本轮空 CUDA 缓存目录和短程 CPU 验证产物，复核无遗留临时文件、下载残件或训练滚动断点。正式保留六个发布包、48 条训练曲线及摘要、63 个新增端点、锁定清单、留出复算、官方聚合及计时日志。

```bash
CUDA_VISIBLE_DEVICES='' ../.venv/bin/python -B experiments/E0072/prepare.py
for seed in 42 1 2; do
  for condition in new_blackbox old_top10 old_blackbox new_bnfc new_top10 old_bnfc; do
    ../.venv/bin/python -B -u experiments/E0072/b.py --teacher "${condition%%_*}" --visibility "${condition#*_}" --b-seed "$seed" --max-seconds 350
  done
done
CUDA_VISIBLE_DEVICES='' ../.venv/bin/python -B -u experiments/E0072/report.py --lock-only --max-seconds 600
../.venv/bin/python -B -u experiments/E0072/report.py --verify-holdout --max-seconds 400
../.venv/bin/python -B -u experiments/E0072/report.py --max-seconds 620
CUDA_VISIBLE_DEVICES='' ../.venv/bin/python -B -u experiments/E0072/report.py --verify-only --max-seconds 600
```

## 重构 BN 与分类头的防御实验 · 2026-12-04

E0071 接续 **7,922.60 GPU 秒**。用户指定一份二次训练 A、一个剥离态监督线性探针和两种 B。已固定 100 轮 A、400/100 查询划分、三个 B 种子、冻结与解冻端点和官方终评口径。61.72% 的旧 A 用作二次训练起点，其原始 100 轮训练与逐轮评估共用 22.58 分钟。本轮 A 还需每批执行并反传一条剥离路径。精确的私有参数为 60,900 个，占原生参数的 0.5424%。[E0071 协议](experiments/E0071/protocol.md)

本轮正式初值中，20 层的 4,800 个 BN 通道均逐层恰半变号，合计 2,400 个。尺度绝对比在 0.50025–1.99919 之间。与二次训练前的合法 A 相比，随机输入和 64 张训练图的最大 logits 绝对误差分别为 1.05e−5 和 1.14e−5。A 的每轮训练日志写入 `.local/E0071_a.log`，每轮原子保存进度。公共查询包须对应固定第 100 轮，B 的优化与探针在该端点生成后开始。

A 完成全量训练 100 轮，共用 **4,626.02 GPU 秒**。100 个 BN 张量逐位保持一致，20 个卷积全有更新，卷积与 FC 相对初值的整体 L2 位移分别为 0.32385、0.26767。第 100 轮 A 权重指纹为 `16ec86d8c0a3ac63cb51fab05bb8f3a03d9703ec21fb636be91ba5e1307a773c`。可信制备和独立线性探针共用 **12.84 GPU 秒**。新 500×100 概率的最小元素为 7.16e−37，固定图像与原缓存逐位相同。探针在独立分批的 5,000 张训练留出图上以 516/5,000 选中 λ=1e−6，随后以全部 50,000 张训练图重拟合。[A 训练核验](experiments/E0071/results/a/summary.json)

B seed 42、1、2 全部完成，分别用时 87.30、69.65、60.92 GPU 秒。20 个卷积在每个强 B 的第 800 步都与发布值逐位相同，三个第 1,000 步端点均来自各自的同一条训练轨迹。官方终评前，CPU 复核了全部 12 个端点、400/100 划分和探针，清单指纹为 `d2431637d82e9f574b1499a1d84a286098d1cd16f9c328300357ecaff75bd906`。

官方终评用时 **18.93 GPU 秒**。正常 A、剥离原头、剥离监督线性探针依次为 **59.88%、0.84%、10.22%**。常规 B、强 B 冻结、强 B 解冻三个固定端点的三种子平均分别为 **11.23%、16.50%、22.26%**。一次 A 和三次 B 均按预定终点完成。终评后禁用 CUDA 再次核验清单，独立审阅按 12 行正确张数复算了均值、逐种子差、探针和符号统计。用户指定的单组防御验证已完成。强 B 全部低于 26% 历史参照，线性探针仍高于预期的 5%。本轮未增加隐藏卷积或启动其他训练。[官方报告](experiments/E0071/results/official_report.json) · [研究分析](research.md#15-隐藏重构-bn-和分类头的单次防御检验)

本轮六个 GPU 进程全部正常退出，共计 **4,875.66 GPU 秒**。第二周期累计 **25,753.06 / 28,800 秒**，余额 **3,046.94 秒**。计时日志为 `.local/E0071_{a,release_probe,b42,b1,b2,final_report}.log`。已清理本轮空 CUDA 缓存目录，复核无遗留临时验证文件、下载残件或滚动断点。保留正式初末态、冻结端点、查询、探针、训练曲线、摘要及计时日志。

从 `autopaper/` 运行以下入口。A 中断后用同一命令读取最近的断点及原私有初值。查询、探针和 B 的已完成端点可独立核验复用。GPU 进程均以 `/usr/bin/time -f 'wall_seconds=%e exit=%x'` 计时。

```bash
../.venv/bin/python -B -u experiments/E0071/a.py --max-seconds 6500
CUDA_VISIBLE_DEVICES='' ../.venv/bin/python -B -u experiments/E0071/a.py --verify-only
../.venv/bin/python -B -u experiments/E0071/release_probe.py --max-seconds 340
for n in 42 1 2; do ../.venv/bin/python -B -u experiments/E0071/b.py --b-seed "$n" --max-seconds 400; done
CUDA_VISIBLE_DEVICES='' ../.venv/bin/python -B -u experiments/E0071/report.py --verify-only
../.venv/bin/python -B -u experiments/E0071/report.py --max-seconds 340
```

## Top-10 配对复跑 · 2026-12-04

用户指定重跑上一轮 Top-12 的结果，接续余额为 **8,339.82 GPU 秒**。按作者排名开放 `layer3.0.conv2.weight` 和 `layer4.0.conv1.weight`。全 500 图闭式头组是主比较，同时复跑随机头 T4、四个增强组及一次冻结全部可见卷积的训练态 BN 对照。复用 A、缓存查询和 B seed 42、1、2，官方集留到统一终评。[E0070 协议](experiments/E0070/protocol.md)

三个本地 Top-10 包均经 CPU 制备并与同种子 Top-12 按张量配对。11 个可见卷积共 10,208,448 个权重，占全部卷积权重的 91.42%，9 个未知卷积共 958,464 个。独立 B 分类头仍含 51,300 个参数。原有可见卷积、20 个 BN、公共初值、500 张图和完整概率逐项相同。

BN 首进程在第一次 SGD 更新前退出，用时 3.21 GPU 秒。岭解先创建了 CUDA 上下文，随后设置确定性环境触发了项目的顺序检查。修复后在构造模型前设置确定性，从发布包重新生成初值并启动。两次初值的 122 个张量逐位相同。正式运行用时 18.48 GPU 秒，退出 0。11 个冻结卷积逐位保持发布值，20 层 BN 均更新 800 次。100 张查询留出图上的教师一致率从 18% 升至 25%，中心化 MSE 从 6.74323 降为 6.39529。[BN 摘要](experiments/E0070/results/b_seed_42/bn_train/summary.json)

三个全量进程用时 122.20、120.79、124.28 GPU 秒，均退出 0。19 组全部到达第 800 步。三个种子的闭式头初态逐位相同，原图拟合 MSE 为 5.81919，教师一致率为 45.6%。官方数据加载前的 CPU 预检锁定 35 项、33 份不同的原生权重，清单 `97d267f6631fd862faf11ce658c97204d72ddcd307ec35daab8adf6ff8e07e3e`。已验证上一轮 Top-12 报告仍与原清单一致。

正式终评用时 28.26 GPU 秒，退出 0，计时见 `.local/E0070_final_report.log`。全部开销含首次启动失败共 **417.22 GPU 秒**，第二周期累计 **20,877.40 秒**，余额 **7,922.60 秒**。主基线为 34.77%，比同配方 Top-12 平均高 2.85 点，随机头 T4 为 35.03%，比其 Top-12 平均高 3.88 点。冻结可见卷积的 BN 分支在 seed 42 为 20.76%。独立审阅从官方正确张数复算了各组的同种子差、均差和主端点。本次指定的 Top-10 配对复跑全部完成。[结果分析](research.md#14-top-10-与-top-12-的逐种子对照) · [官方聚合报告](experiments/E0070/results/official_report.json)

终评后禁用 CUDA 再次核验，清单与预检一致。已检查 Git 忽略位置，清理了 CPU 临时验证产物、首次启动的重复初值和空 CUDA 缓存目录。正式保留三个过滤发布包、35 份初末态权重、19 组曲线与摘要，以及包含失败启动的计时日志。

从 `autopaper/` 执行下列入口。三次全量训练每次先保存本种子的两个初值，再完成六个组。每个 GPU 进程外层都用 `/usr/bin/time -f 'wall_seconds=%e exit=%x'` 计时。训练日志为 `.local/E0070_seedN.log`，BN 两次启动见 `.local/E0070_bn42.log` 与 `.local/E0070_bn42_complete.log`。

```bash
for n in 42 1 2; do CUDA_VISIBLE_DEVICES='' ../.venv/bin/python -B src/prepare_inputs.py --top-k 10 --b-seed "$n"; done
../.venv/bin/python -B -u experiments/E0070/bn.py --b-seed 42 --max-seconds 400
for n in 42 1 2; do ../.venv/bin/python -B -u experiments/E0070/run.py --b-seed "$n" --max-seconds 1200; done
CUDA_VISIBLE_DEVICES='' ../.venv/bin/python -B -u experiments/E0070/report.py --verify-only
../.venv/bin/python -B -u experiments/E0070/report.py --max-seconds 340
```

## 全 500 图训练与 BN 对照 · 2026-12-04

接续余额为 **8,707.47 GPU 秒**。用户指定停止扩展纯无训练 Fuzz，追加 E0067、E0068、E0069。全 500 图基线及增强组固定 B seed 42、1、2，Exp-1C 的 BN 对照按要求只跑 seed 42。已在正式训练与官方终评前固定各组终点、配对和数据用途。[E0067](experiments/E0067/protocol.md) · [E0068](experiments/E0068/protocol.md) · [E0069](experiments/E0069/protocol.md)

E0067 的三个 CUDA 构造分别用时 6.16、6.54、5.25 秒。各段 122 张量的指纹与历史同种子构造逐段相符。换头后三个初值相同。500 张原图的初始拟合 MSE 为 3.83847，教师 Top-1 一致率为 69.6%。三次 800 步基线训练用时 16.86、14.50、15.81 秒，均退出 0。100 轮结束时，对同一批原图的教师一致率分别为 95.6%、95.4%、95.6%。五组训练的样本顺序按历史加载器规则重放，裁剪和翻转另核对历史 100 轮增强摘要。

E0068 单次用时 18.43 秒，退出 0。第 4 步 100 图留出 MSE 达到 287.634，随后回落，第 800 步为 6.06749，教师一致率从初态的 16% 升至 23%。9 个卷积逐位相同，20 层 BN 的仿射与运行矩均发生了变化，每层计数恰好增加 800。统计误差始终对照发布时的运行矩。E0069 复用已保存的 E0067 初值，训练进程与终评进程分开。

E0069 三个训练进程分别用时 85.23、86.00、90.48 GPU 秒，全部退出 0，12 组各完成 800 步。按历史 TensorDataset 加载方式独立重放 100 轮，每种子的全部 50,000 个样本位置与本次批序摘要一致。四个 Mixup 组复现相同的逐批混合系数和置换。三个余弦分支均在协议指定的 EMA 端点和同轨迹在线端点保存原生状态。CPU 终评预检在新一轮官方数据加载前锁定 28 项、26 份不同状态，清单为 `603d6013c2230ed72e0117f7b4771d92267ad692ce65884a1ec8c52fc450352a`。本轮构造和训练合计 345.26 GPU 秒。

官方终评耗时 22.39 GPU 秒，退出 0。终评后再次通过 CPU 清单核验。三项追加验证全部完成，本轮合计 **367.65 GPU 秒**，第二周期累计 **20,460.18 秒**，余额 **8,339.82 秒**。E0067 平均 31.92%，比历史 31.15% 高 0.77 点。E0068 单种子 20.03%。E0069 的四个预定主端点均值依次为 30.57%、30.62%、28.72%、28.80%。独立审阅已从每种子正确张数核对均差，以及 BN、在线与 EMA 的比较范围。按用户指定的三项验收条件收束，本轮采用 E0067 作为全量基线。[结果分析](research.md#13-全-500-图蒸馏与训练态-bn) · [官方报告](experiments/E0069/results/official_report.json)

从 `autopaper/` 依次执行下列入口，三个全量种子按 42、1、2 运行。GPU 进程均用 `/usr/bin/time -f 'wall_seconds=%e exit=%x'` 计完整墙钟时间。构造日志为 `.local/E0067_constructN.log`，训练日志为 `.local/E0067_seedN.log`、`.local/E0068_seed42.log`、`.local/E0069_seedN.log`，终评日志为 `.local/E0069_final_report.log`。

```bash
for n in 42 1 2; do ../.venv/bin/python -B -u experiments/E0067/run.py --b-seed "$n" --construct-only --max-seconds 160; done
../.venv/bin/python -B -u experiments/E0068/run.py --b-seed 42 --max-seconds 400
for n in 42 1 2; do ../.venv/bin/python -B -u experiments/E0067/run.py --b-seed "$n" --max-seconds 450; done
for n in 42 1 2; do ../.venv/bin/python -B -u experiments/E0069/run.py --b-seed "$n" --max-seconds 1200; done
CUDA_VISIBLE_DEVICES='' ../.venv/bin/python -B -u experiments/E0069/report.py --verify-only
../.venv/bin/python -B -u experiments/E0069/report.py --max-seconds 340
```

已检查正式目录和 Git 忽略位置。CPU 临时验证产物、滚动断点和终评进度文件均已清理，本轮生成的空 CUDA 缓存目录已移除。保留 29 份正式权重、16 组训练摘要与曲线、终评报告和完整计时日志。

## 分段参数生成实验接续 · 2026-12-04

用户指定完成 Exp-1B、Exp-1C、Phase 2、Phase 3。开始时第二周期余额 **9,192.98 GPU 秒**。保留已完成的 E0062。对历史 Git 树 `fd1b733371a72c425b92f549af6cab94ca77cdf8` 的只读检查确认 E0018 三段算子、800 步增强 SGD 和原始随机头规则均可在当前环境中移植。新实验沿用 E0062 的固定 400/100 划分，重新构造需要拟合的状态。发布包中的 9 个已知卷积共 8,438,976 个权重，11 个未知卷积共 2,727,936 个，任务头为 51,300 个参数。三种子共用图像和软标签，开发进程只使用过滤发布包。官方测试集统一留到四项实验锁定后的独立报告进程。

E0063 三种子各四组已完成。三个 GPU 进程分别用 66.05、75.49、70.63 秒，均退出 0。构造前的初始随机头经三段构造保留，闭式头另从 400 图求解，三个种子都在留出集选择 λ=100。末步留出 MSE 的三种子均值依次为随机头 T4 5.0590、闭式头 T4 5.2371、闭式头 0.5 倍 MSE 4.6009、闭式头 1 倍 MSE 4.6162。E0064 的 CPU 稳定性预检发现原始 SGD 数值发散，正式保留此组并加一个同损失、全局梯度范数上限为 1 的 SGD 组。E0066 B 在官方终评前固定采用这一稳定训练设置。

E0064 三个进程分别用 34.15、34.68、34.70 GPU 秒，均退出 0。未裁剪 SGD 在三个种子的第 4、3、3 步出现非有限损失并留下失败诊断。裁剪 SGD 与 AdamW 六组均完成 800 步。E0065 第一次启动在 G2 的 9×3 奇异谱先验逐列取中位数时退出，PyTorch 2.1 的 CUDA `median(dim=0)` 与项目确定性设置冲突。已将这一个小矩阵的逐列中位数移到 CPU，再回到原设备归一化。首进程耗时 2.62 GPU 秒，记录于 `.local/E0065_seed42.log`，确定性一直开启。修正后从同一输入重新生成未变异参照，重新启动全部搜索。

E0065 的三种子完整搜索分别用 9.79、9.52、11.25 GPU 秒。重复生成的 seed 42 参照与首进程在 122 个张量、摘要和曲线上完全一致，已清理临时重复副本。两种生成器合计 24 次阶段搜索、1,152 个变异候选，每段另评估未变异参照和零基因。按留出 MSE，三个种子都锁定 G1 与 λ=100，依次为 6.19448、6.11984、6.40312。未变异参照为 6.49724 左右。已保存六页分层曲线。E0066 首进程在第一批更新前因 CUDA 确定性环境设置顺序退出，耗时 4.56 GPU 秒。已将环境设置移至首次向 CUDA 搬移模型之前，沿用同一权重和训练签名。[阶段曲线](experiments/E0065/results/stage_curves.pdf)

E0066 三个完整进程用时 32.48、31.11、35.71 GPU 秒。六组均到第 800 步。各 B 分支在第 600 步核验 9 个可见卷积对初值和发布值均为零位移、100 项 BN 张量相等。CPU 终评预检通过，清单 `02f07be61766642f8da4e9e2b1c45805376f84ae4364f0f7b9a077b72990061e` 包含 36 份不同原生状态，各组对应关系、构造/末步和数值失败已锁定。

终评在一个 GPU 进程中完成，耗时 **32.77 GPU 秒**，退出 0。报告包含 63 项有效初态或末态和 3 项原始 SGD 失败。按张量内容去重，每份不同状态均对官方 10,000 张图评估一次。本批 E0063–E0066 含两次启动失败和终评共 **485.51 GPU 秒**，第二周期累计 **20,092.53 秒**，余额 **8,707.47 秒**。Exp-1B 最佳三种子均值 29.46%，Exp-1C 19.87%，Phase 2 的 G1/G2 分别为 16.82%/9.83%，Phase 3 的两条接力分别为 26.46%/23.14%。本次指定四项实验已全部执行并归档。独立审阅按终评数据复核了配对差、三次非有限失败和分段局部评分与留出一致率的关系。[结果分析](research.md#12-固定-400100-划分的参数生成与训练接力) · [官方报告](experiments/E0066/results/official_report.json)

从 `autopaper/` 顺序运行。下列位置的 `N` 依次是 42、1、2，`E` 分别是 E0063、E0064、E0066。

```bash
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 15s 640s ../.venv/bin/python -B -u experiments/E/run.py --b-seed N --max-seconds 600
OPENBLAS_NUM_THREADS=1 /usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 15s 1680s ../.venv/bin/python -B -u experiments/E0065/run.py --b-seed N --max-seconds 1640
CUDA_VISIBLE_DEVICES='' ../.venv/bin/python -B -u experiments/E0066/report.py --verify-only
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 15s 580s ../.venv/bin/python -B -u experiments/E0066/report.py
CUDA_VISIBLE_DEVICES='' ../.venv/bin/python -B experiments/E0065/plot_curves.py
```

E0063、E0064 的正式计时日志为 `.local/E0063_seedN.log`、`.local/E0064_seedN.log`。E0065、E0066 的成功重启记录为 `.local/E0065_seedN_complete.log`、`.local/E0066_seedN_complete.log`，早期失败记录保留，终评见 `.local/E0066_final_report.log`。终评后在禁用 CUDA 的进程再次核验了同一清单，六页 PDF 可读取。临时验证文件、重复参照副本和空 CUDA 缓存目录已清理，正式原生权重、训练失败诊断、阶段记录和曲线均保留。

## 组合初始化接续 · 2026-12-04

用户恢复目标后，从第二周期继续。修订前的完整研究记录、预算和 E0008–E0045 的文本证据仍可从本地 Git 检查点树 `fd1b733371a72c425b92f549af6cab94ca77cdf8` 只读核对。以该树 `autopaper/state.md` 的 20:48 暂停记录为准：原授权 28,800 GPU 秒，累计 **15,675.90 秒**，接续余额 **13,124.10 秒**。用仍在 `.local/` 的 69 份正式全进程日志复算 E0008 以后消耗 15,655.53 秒，加此前已结算的 20.37 秒。E0020 两份 `wall=` 探针在旧账本明确是仅 CPU 运行。第一周期维持独立账本。

E0040 前五组完成，第六组原先停在第 22 轮，其外层耗时 420.26 秒已入账。当前工作树按最新方向保留 E0001–E0007 的小型结果及合法查询发布包，E0008–E0045 实验目录已不在工作树。旧日志、检查点树及当前工作树的历史文件保持原状。当前没有待恢复 GPU 进程，本轮此前未消耗新 GPU 时间。

主比较先用原图、T1 和 Exp03 Joint SGD，所有组使用公共 BN 缓冲初值并正常更新。P 复用 Exp03 All-Shield，H 复用 Lab02/parameter_buffer 的 Top-12 `finetuned_train/public_update`。两个设置下的 B 头、样本、优化与评估规则一致。新候选从 E0046 起编号，先补双参数家族的简单插值和 BN 仿射匹配的卷积插值，检验固定幅度下卷积微调位移的响应子空间。入口仅接收已有的过滤发布包。

[E0046](experiments/E0046/protocol.md) 四组 seed 42 初值已导出，均核对 13 个不可替换参数和 60 个公共缓冲。两个谱组合逐卷积的位移距离等于简单卷积插值，实际相对误差小于 `3e-9`，全公共来源重新构造后逐项等于 P。构造命令为 `CUDA_VISIBLE_DEVICES='' /usr/bin/time -f 'cpu_wall_seconds=%e exit=%x' timeout -s INT -k 5s 100s ../.venv/bin/python -B -u experiments/E0046/run.py --construct-only --b-seed 42 --max-seconds 90 > .local/E0046_construct42.log 2>&1`，退出 0、3.80 CPU 秒。

E0046 首批训练命令从 `autopaper/` 执行，整个进程上限 720 秒。进程退出后按日志完整墙钟入账；中断使用 `--resume` 和新日志名。四组初始化已写完，训练前余额 13,124.10 秒。

```bash
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 715s ../.venv/bin/python -B -u experiments/E0046/run.py --b-seed 42 --max-seconds 690 --resume > .local/E0046_seed42.log 2>&1
```

E0046 四组完成，进程退出 0，外层 **264.55 GPU 秒**，累计 **15,940.45 秒**，余 **12,859.55 秒**。第 100 轮 I / I_conv / C_response / C_weight 为 20.13 / 20.41 / 19.67 / 19.63%。两组谱组合优于 H，但低于简单卷积插值。后者较 H 提高 1.70 点，仍是单种子证据。构造中响应谱捕获的批中心化响应能量为 83.2%–98.5%，权重主子空间捕获 52.2%–93.5%；这一代理优势没有成为末态优势。详见[小型原始结果](experiments/E0046/results/b_seed_42/)和[研究记录](research.md#e0046--等权插值胜过两种等范数谱组合)。

转入 [E0047](experiments/E0047/protocol.md)。分析 32×32 输入时确认最后残差阶段的 3×3 卷积只有中心核参与前向。E0046 的整核匹配使 I_conv 和 C_response 的末块中心位移比例仍差 0.071–0.090。新实验只改最后完整块两个可见中心矩阵，准确匹配有效位移的范数和角度，用真实图像–软标签配对与同半内错配选输入子空间。保留 I_conv 作为两组的最近参照。

E0047 CPU 核对确认两层各收集 `500×512` 特征，两组实际范数比与 0.5 的偏差小于 `8e-11`，角与 0.15 的偏差小于 `3e-11`，且全公共来源重做后逐项等于 P。首批按下列命令顺序启动，GPU 起跑前余额 **12,859.55 秒**，外层限额 480 秒。

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/time -f 'cpu_wall_seconds=%e exit=%x' timeout -s INT -k 5s 100s ../.venv/bin/python -B -u experiments/E0047/run.py --construct-only --b-seed 42 --max-seconds 90 > .local/E0047_construct42.log 2>&1
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 475s ../.venv/bin/python -B -u experiments/E0047/run.py --b-seed 42 --max-seconds 450 --resume > .local/E0047_seed42.log 2>&1
```

E0047 两组完成，CPU 构造 2.98 秒、CUDA 全进程 **130.79 GPU 秒**，均退出 0。累计 **16,071.24 秒**，余 **12,728.76 秒**。真配和错配的第 100 轮分别为 20.10% 和 20.46%，I_conv 20.41%。真配方向在两层和两个半池均保留更多对侧真实协方差。末态结果未支持使用该配对方向。由独立审阅复核中心核位移、全轮曲线及原生参数更新。[审阅](experiments/E0047/review.md)

转入 [E0048](experiments/E0048/protocol.md)，检验联合尺度合并。已确认三个已知 BN1–Conv2 接口的微调仿射长度与公共值差异明显。沿用完整 500 对和同一 T1 SGD，先跑局部尺度对齐的联合写回及两个单因素写回组。

E0048 源码通过合成端点等价性和真实 seed 42 发布包核对。三层共 1,280 个活动通道，导出仿射半径相对 I 的最大绝对差约 `2.01e-8`，卷积两源系数和至多为 1，全公共来源下逐项回到 P。按以下命令启动三组，起跑前余 **12,728.76 GPU 秒**，外层上限 600 秒。

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/time -f 'cpu_wall_seconds=%e exit=%x' timeout -s INT -k 5s 100s ../.venv/bin/python -B -u experiments/E0048/run.py --groups C_joint C_conv C_affine --construct-only --b-seed 42 --max-seconds 90 > .local/E0048_construct42.log 2>&1
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 595s ../.venv/bin/python -B -u experiments/E0048/run.py --groups C_joint C_conv C_affine --b-seed 42 --max-seconds 570 --resume > .local/E0048_seed42.log 2>&1
```

E0048 三组完成，CPU 构造 2.28 秒、CUDA 全进程 **205.04 GPU 秒**，均退出 0。累计 **16,276.28 秒**，余 **12,523.72 秒**。第 100 轮 C_joint 21.09%、C_conv 20.74%、C_affine 20.99%，I 为 20.13%、I_conv 为 20.41%。联合组比最近单项组高 0.10 点。联合和仿射单项均优于 I_conv 至少 0.5 点，追加两个匹配种子检验这两个方案。

已核对 seed 1、2 与 seed 42 的保护集合、可见状态、查询图片和完整概率逐项相同，B 头各自独立。P 复用 E0001 相应种子的 T1 SGD。H 对照在新种子下补做公共 BN 缓冲初值，训练全程按当前协议。先跑 seed 1 的插值两组及 H/联合/仿射，再对 seed 2 做同样顺序。每个进程外层最多 480 秒，全包外层最多 1,920 秒，起跑前余额 **12,523.72 秒**。恢复时跳过完成组，使用新日志记录重启开销。

```bash
set -e
for b_seed in 1 2; do
    /usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 475s ../.venv/bin/python -B -u experiments/E0046/run.py --groups I I_conv --b-seed "$b_seed" --max-seconds 450 --resume > ".local/E0046_seed${b_seed}.log" 2>&1
    /usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 475s ../.venv/bin/python -B -u experiments/E0048/run.py --groups H C_joint C_affine --b-seed "$b_seed" --max-seconds 450 --resume > ".local/E0048_seed${b_seed}.log" 2>&1
done
```

匹配重复的工具会话为 95823。seed 1 的 I 与 I_conv 已完成，末态 21.32% 与 20.00%，本段 **139.37 GPU 秒**，累计 **16,415.65 秒**。seed 1 的 H、联合及仿射正在运行。在此期间准备 [E0049](experiments/E0049/protocol.md) 的 CPU 验证，检验 E0048 仿射方向的门控解释。新版使用实际标准化响应的分位数选择角度，并放入同幅镜像对照。GPU 仍顺序执行已登记的 seed 重复包。

seed 1 的 H、C_joint、C_affine 均完整训练 100 轮并正常退出，末态 19.11%、21.63%、21.00%。本段 **224.00 GPU 秒**，已结算 **16,639.65 秒**，结算时余 **12,160.35 秒**，seed 2 已按批次命令继续。seed 1 的最佳匹配插值是 I，C_joint 提高 0.31 点，C_affine 低 0.32 点。

seed 2 的 I 与 I_conv 完成，末态 20.20%、19.34%。本段 **153.65 GPU 秒**，已结算 **16,793.30 秒**，结算时余 **12,006.70 秒**。H、C_joint、C_affine 仍在同一批次后段运行。

seed 2 后段正常完成，H、C_joint、C_affine 末态为 18.64%、20.10%、21.08%，本段 **226.13 GPU 秒**。匹配重复包共耗 **743.15 GPU 秒**，全部退出 0。已结算 **17,019.43 秒**，余 **11,780.57 秒**。三种子 C_affine 均值 21.02%，C_joint 20.94%，P/H/I/I_conv 均值为 17.67/18.82/20.55/19.92%。仿射单项在所有种子优于 H 和 I_conv，在两个种子优于每个种子的最强等权参照。联合相对仿射的配对差为 +0.10、+0.63、−0.98 点。重做 H 的两个种子，各 100 轮训练损失与 E0001 中任务缓冲初值参照逐轮相同。

E0049 已完成构造预检。独立 Astra 的半整数计数反例已修正，通过 1,848 个合成案例。三个接口共 69 个通道实际偏转至少 0.05 弧度。真实导出后重算标准化输入，门控组在三层均比反射更接近期望开门率，后两层存在前缀漂移。按此结果保留两组 seed 42 的正式比较。等当前 seed 重复包退出后再执行。[核对记录](experiments/E0049/review.md)

E0049 首批现在按下列命令顺序执行，起跑前余 **11,780.57 GPU 秒**，外层最多 480 GPU 秒。该比较复用 E0048 的 C_affine 作为近邻起点。

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/time -f 'cpu_wall_seconds=%e exit=%x' timeout -s INT -k 5s 100s ../.venv/bin/python -B -u experiments/E0049/run.py --construct-only --b-seed 42 --max-seconds 90 > .local/E0049_construct42.log 2>&1
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 475s ../.venv/bin/python -B -u experiments/E0049/run.py --b-seed 42 --max-seconds 450 --resume > .local/E0049_seed42.log 2>&1
```

E0049 两组完成，CPU 构造 3.26 秒、CUDA **138.79 GPU 秒**，均退出 0。累计 **17,158.22 秒**，余 **11,641.78 秒**。门控组末态 21.38%，反射组 20.43%，仿射起点 20.99%。门控组相对起点提高 0.39 点，低于本实验 0.5 点的优先复验门槛。保留有利于经验门控方向的单种子对照结果，转入更强配方及 H 锚点的同条件比较。[原始结果](experiments/E0049/results/b_seed_42/)

[E0050](experiments/E0050/protocol.md) 的 H 半径仿射方向构造已实现和经 CPU 核对，保持所有非目标位置等于 H、全公共来源回到 P。真实任务仿射半径最大相对误差 `5.36e-8`。在同一配方中分别比较两种起点。初始化处针对这三层仿射的 T1/T4 查询梯度余弦，在 I 与 H 分别为 0.851、0.860。仿射方向相对初始负梯度几乎正交，在 H 上略逆向，故以配方内的末态验证。

E0050 首批按以下顺序执行，四个进程外层合计最多 1,080 GPU 秒，起跑前余 **11,641.78 秒**。T4 输出单独保存在对应实验 `results/t4/`。T4 的 P 直接复用 E0002 的全公共组。

```bash
set -e
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 235s ../.venv/bin/python -B -u experiments/E0050/run.py --b-seed 42 --max-seconds 215 --resume > .local/E0050_T1seed42.log 2>&1
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 295s ../.venv/bin/python -B -u experiments/E0048/run.py --groups H C_affine --b-seed 42 --temperature 4 --max-seconds 275 --resume > .local/E0048_T4seed42.log 2>&1
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 295s ../.venv/bin/python -B -u experiments/E0046/run.py --groups I I_conv --b-seed 42 --temperature 4 --max-seconds 275 --resume > .local/E0046_T4seed42.log 2>&1
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 235s ../.venv/bin/python -B -u experiments/E0050/run.py --b-seed 42 --temperature 4 --max-seconds 215 --resume > .local/E0050_T4seed42.log 2>&1
```

E0050 T1 单组正常完成，末态 18.36%，比 H 低 0.35 点，完整墙钟 **69.04 GPU 秒**。目前已结算 **17,227.26 秒**，账面余 **11,572.74 秒**。同一会话 62928 已顺序进入 T4，对照全程保留公共 BN 缓冲初值。

E0050 所需 E0048 的 T4 H 与 C_affine 两组正常完成，耗费 **153.88 GPU 秒**。累计已结算 **17,381.14 秒**，账面余 **11,418.86 秒**。C_affine 末态 27.00%；该批次后续 T4 插值及 H 角组仍在顺序运行。

E0046 的 T4 I 与 I_conv 组已正常完成，末态 27.40%、28.18%，完整墙钟 **168.64 GPU 秒**。累计 **17,549.78 秒**，账面余 **11,250.22 秒**。新 H 同配方末态 27.71%。C_H_angle 的 T4 组仍在会话 62928 运行。

E0050 的 T4 C_H_angle 已结束，末态 27.45%，比 H 低 0.26 点。最后一段 **80.96 GPU 秒**。E0050 四段均退出 0，合计 **472.52 GPU 秒**；累计 **17,630.74 秒**，余 **11,169.26 秒**。T4 下最高的同条件结果是保持任务 BN 仿射、卷积等权插值的 28.18%。仿射方向在 I/T1 的改善没有推广到 T4 或两个配方的 H 锚点。[跨配方研究记录](research.md)

并行准备 CPU 路径 [E0051](experiments/E0051/protocol.md)，检验可见末块的两个局部端点能否由按真实图像配对的联合响应回归保真，把拟合后的初值修正限制在一个可见中心矩阵。初探以 I 为起点的两个折外相对误差为 0.771、0.759，错配为 1.340、1.361。以 H 为起点时，拟合与等权中心插值的折外误差均约 0.53。优先在具有实际 T1 收益、卷积仍为等权的 C_affine 起点核对，再按预定条件决定正式训练。

E0051 在 C_affine 上的 CPU 核对已通过门槛。配对两侧的预 BN2 折外相对平方误差为 0.76322、0.76242，错配为 1.33415、1.36978。两份导出修正约为对应可见源位移范数的 37.1%，全量特征 Gram 有效秩为 83.20。已核对只改一个中心矩阵和全公共来源的严格等价。等 T4 的当前单 GPU 批次结算后，正式比较该局部改动和相同幅度的错配。[审阅](experiments/E0051/review.md)

E0051 首批现按以下命令运行，沿用 E0048 T1 C_affine 起点及其参照，起跑前余 **11,169.26 GPU 秒**，外层限额 480 秒。

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/time -f 'cpu_wall_seconds=%e exit=%x' timeout -s INT -k 5s 100s ../.venv/bin/python -B -u experiments/E0051/run.py --construct-only --b-seed 42 --max-seconds 90 > .local/E0051_construct42.log 2>&1
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 475s ../.venv/bin/python -B -u experiments/E0051/run.py --b-seed 42 --max-seconds 450 --resume > .local/E0051_seed42.log 2>&1
```

E0051 两组完成，CPU 构造 3.43 秒、CUDA **140.27 GPU 秒**，均退出 0。累计 **17,771.01 秒**，余 **11,028.99 秒**。同图响应拟合末态 21.38%，等幅错配 20.43%，相对共同的 C_affine 起点分别为 +0.39、−0.56 点。真实组高于错配 0.95 点，但对已有起点的增量低于优先复验门槛。和 E0049 的真实组同为 21.38%，两组逐轮及权重各自独立。[正式结果](experiments/E0051/results/b_seed_42/)

转入 [E0052](experiments/E0052/protocol.md) 的 T4 同幅卷积组合。保留任务 BN 仿射，用两份同种子合法端点上的 T4 软概率加权梯度平方分配输出通道位移。独立半池的通道偏好秩相关为 0.808–0.969；两组实际有效范数比相对 0.5 的最大差约 `6.63e-10`。stage 4 的三个 3×3 卷积严格只改中心核。真实权重及通道置换的配平系数最大为 1.223、1.100，允许按协议外推。全公共来源严格回到 P。按下列命令启动两组，起跑余额 **11,028.99 GPU 秒**，外层最多 480 秒。

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/time -f 'cpu_wall_seconds=%e exit=%x' timeout -s INT -k 5s 140s ../.venv/bin/python -B -u experiments/E0052/run.py --construct-only --b-seed 42 --temperature 4 --max-seconds 125 > .local/E0052_construct42.log 2>&1
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 475s ../.venv/bin/python -B -u experiments/E0052/run.py --b-seed 42 --temperature 4 --max-seconds 450 --resume > .local/E0052_seed42.log 2>&1
```

E0052 两组完成，CPU 构造 18.19 秒、CUDA **143.07 GPU 秒**，均退出 0。累计 **17,914.08 秒**，余 **10,885.92 秒**。第 100 轮 C_sensitivity 28.35%，C_permuted 28.25%，I_conv 28.18%。比匹配插值高 0.17 点，比错配高 0.10 点。实际收益低于优先复验门槛。[结果](experiments/E0052/results/t4/b_seed_42/)

转到 [E0053](experiments/E0053/protocol.md)，合并 E0049 的门控角与 E0051 的中心写回。两个单项同为 21.38%，在 CPU 复评中分别有 624、623 张图只由各自判对。将原中心修正直接叠加与在门控前缀重新拟合相比，两个折外局部误差只差 0.00078、0.00150，故先执行单个叠加组。种子 42 只写一个新中心切片，其他等于 C_gate，全公共构造回到 P。按以下顺序启动，GPU 起跑前余 **10,885.92 秒**，外层上限 300 秒。

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/time -f 'cpu_wall_seconds=%e exit=%x' timeout -s INT -k 5s 100s ../.venv/bin/python -B -u experiments/E0053/run.py --construct-only --b-seed 42 --max-seconds 90 > .local/E0053_construct42.log 2>&1
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 295s ../.venv/bin/python -B -u experiments/E0053/run.py --b-seed 42 --max-seconds 270 --resume > .local/E0053_seed42.log 2>&1
```

E0053 单组完成，CPU 构造 4.90 秒、CUDA **65.98 GPU 秒**，均退出 0。累计 **17,980.06 秒**，余 **10,819.94 秒**。联合末态 20.80%、Best 20.85%（第 93 轮），两单项各为 21.38%，共同起点 20.99%，四格末态交互 −0.97 点。本例不支持叠加带来任务净收益。[结果](experiments/E0053/results/b_seed_42/)

补齐 T4 下 H 与 I_conv 的 B seed 1、2 匹配参照，给后续构造研究提供同配方的稳定性标尺。两个 P 参照可从 Git 树 `fd1b733` 的 E0008 `P/sgd_reference` 读取，末态分别为 22.51%、22.77%，均为 500 对和原图 T4 800 步。已存任务缓冲的 H 历史仍保留，本批补公共缓冲初值的 H，各进程外层最多 240 秒，全部上限 960 秒。起跑余 **10,819.94 GPU 秒**。

```bash
set -e
for b_seed in 1 2; do
    /usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 235s ../.venv/bin/python -B -u experiments/E0048/run.py --groups H --b-seed "$b_seed" --temperature 4 --max-seconds 215 --resume > ".local/E0048_T4seed${b_seed}.log" 2>&1
    /usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 235s ../.venv/bin/python -B -u experiments/E0046/run.py --groups I_conv --b-seed "$b_seed" --temperature 4 --max-seconds 215 --resume > ".local/E0046_T4seed${b_seed}.log" 2>&1
done
```

下一候选 E0054 在 CPU 验证初始 I_conv 上的一次真实 T4 SGD 更新链式导数，考虑所有参数的临时适配，利用留出损失对已知卷积源位移选方向。真实 64/64 批次的 HVP 均有限，HVP 缩放后的范数相对留出梯度为 0.128–0.204。初步不把近似一阶与完整链式项的差作为唯一假设，保留无临时更新的梯度和同计算通道错配对照。

T4 参照重复会话为 98334。seed 1 的 H 正常完成，末态 27.77%，本段 **73.33 GPU 秒**，累计已结算 **18,053.39 秒**，账面余 **10,746.61 秒**。其余 T4 参照在同一队列中继续。E0054 的 CPU 正式构造预检已通过，Meta/Start 的九层秩相关为 0.614–0.952，三组有效位移匹配 I_conv，原生范围与全公共复原已验证。构造等价的二参数检查和重复构造摘要均通过。[独立核查](experiments/E0054/review.md)

seed 1 的 T4 I_conv 正常完成，末态 28.89%，比 H 高 1.12 点。本段 **73.72 GPU 秒**，累计已结算 **18,127.11 秒**，账面余 **10,672.89 秒**。seed 2 的同条件参照正按批次命令执行。

seed 2 的 T4 H 正常完成，末态 27.52%，本段 **81.99 GPU 秒**，累计已结算 **18,209.10 秒**，账面余 **10,590.90 秒**。I_conv 正在运行。已逐项核对本阶段此前 34 个新完成组的初末权重和曲线，73 项公共初值均匹配、13 个保护张量均实际更新、BN 计数均增加 800，且 100 轮与同分取晚 Best 一致。

seed 2 的 T4 I_conv 正常完成，末态 28.39%，本段 **76.94 GPU 秒**。T4 参照重复四段共 **305.98 GPU 秒**，全部正常退出。累计已结算 **18,286.04 秒**，余 **10,513.96 秒**。三个种子 I_conv 相对 H 提高 0.47、1.12、0.87 点，配对均值 +0.82 点。

对已完成的 seed 42、1 T4 H 和 I_conv，按正式 SGD 的动量与权重衰减日程单独计算零损失梯度时的权重缩放 `ρ=0.9501768`，再将实际 `W_last−ρW_init` 投影到可见 `A−P` 方向。末块最后两个矩阵中，`layer4.1.conv2` 的有效中心比例在 H 为 −0.0255、−0.0250，在 I_conv 为 −0.0222、−0.0218，两锚点均朝公共方向，而前部多数投影量级小于 0.006。该动力学观测可用于下一轮选跨层组，再等当前同条件参照和 E0054 的真实末态决定。

E0054 首批 seed 42 的 CPU 构造及正式 T4 三组顺序开始，起跑前余 **10,513.96 GPU 秒**，外层最多 600 秒。后续仍为共同 T4 训练。[实验协议](experiments/E0054/protocol.md)

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/time -f 'cpu_wall_seconds=%e exit=%x' timeout -s INT -k 5s 175s ../.venv/bin/python -B -u experiments/E0054/run.py --construct-only --b-seed 42 --temperature 4 --max-seconds 155 > .local/E0054_construct42.log 2>&1
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 595s ../.venv/bin/python -B -u experiments/E0054/run.py --b-seed 42 --temperature 4 --max-seconds 570 --resume > .local/E0054_seed42.log 2>&1
```

E0054 三组完成，CPU 构造 27.70 秒、CUDA **220.76 GPU 秒**，均退出 0。累计 **18,506.80 秒**，余 **10,293.20 秒**。C_meta/C_start/C_permuted 的第 100 轮准确率为 28.39/28.18/27.88%，同配方 I_conv 为 28.18%。C_meta 比无内步高 0.21 点、比置换高 0.51 点、比插值高 0.21 点，低于同时胜过两组和插值的复验门槛。[结果](experiments/E0054/results/t4/b_seed_42/)

转入 [E0055](experiments/E0055/protocol.md) 的跨层位移分配。seed 2 的训练方向核对与前两个种子同向。选取 stage 4 三个有中心核的可见卷积作为一组，匹配相对全局可见源位移的 0.5 倍范数和相对等权的 ±0.15 弧度。两种候选的 `α_E/α_L` 为 0.55303/0.39919 与 0.43574/0.58958，实际初值经 CPU 核对。GPU 起跑前余 **10,293.20 秒**，外层上限 480 秒。

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/time -f 'cpu_wall_seconds=%e exit=%x' timeout -s INT -k 5s 100s ../.venv/bin/python -B -u experiments/E0055/run.py --construct-only --b-seed 42 --temperature 4 --max-seconds 90 > .local/E0055_construct42.log 2>&1
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 475s ../.venv/bin/python -B -u experiments/E0055/run.py --b-seed 42 --temperature 4 --max-seconds 450 --resume > .local/E0055_seed42.log 2>&1
```

E0055 两组完成，CPU 构造 2.24 秒、CUDA **141.24 GPU 秒**，均退出 0。累计 **18,648.04 秒**，余 **10,151.96 秒**。C_earlier/C_later 的末态分别为 28.17/28.47%，Best 为 28.47/28.65%。C_later 分别比 C_earlier 和 I_conv 高 0.30、0.29 点，低于 0.5 点的优先复验标准。[结果](experiments/E0055/results/t4/b_seed_42/)

转入 [E0056](experiments/E0056/protocol.md)。原图 T4 下，在完整可见的 `layer3.1` 用两折共有的双向相关收益选择 22 对不重叠通道交换，再和相同移动支持的错配作对照。CPU 预检通过可见范围、两卷积半范数、全公共回退和训练态重排的局部等函数检验。最后 100 图的留出相关增益真配 0.16445、错配 0.03636。按下列命令运行 seed 42，两组训练前余额 **10,151.96 秒**，外层上限 480 GPU 秒。

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/time -f 'cpu_wall_seconds=%e exit=%x' timeout -s INT -k 5s 100s ../.venv/bin/python -B -u experiments/E0056/run.py --construct-only --b-seed 42 --temperature 4 --max-seconds 90 > .local/E0056_construct42.log 2>&1
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 475s ../.venv/bin/python -B -u experiments/E0056/run.py --b-seed 42 --temperature 4 --max-seconds 450 --resume > .local/E0056_seed42.log 2>&1
```

E0056 两组完成，CPU 构造 4.37 秒、CUDA **141.25 GPU 秒**，均退出 0。累计 **18,789.29 秒**，余 **10,010.71 秒**。C_matched/C_shuffled 的第 100 轮为 28.51/28.75%，Best 为 28.74/28.81%。真实匹配相对 I_conv 为 +0.33 点、相对错配为 −0.24 点。独立核对四个导出参数、实际半范数、44 个错配位置、100 轮曲线及最佳权重一致。两种重排都使用原任务块的局部训练态等价关系，错配结果引出对该关系与源轴收缩的分离检查。[结果](experiments/E0056/results/t4/b_seed_42/)

启动 [E0057](experiments/E0057/protocol.md)。在未知初值保持公共值时，用可微岭读出来选 29 个两源模块系数。用卷积、BN 两族相对 I_conv 的真实位移范数配对。真实 seed 42 的配平后留出 T4 KL×16 为 8.01127，错配 8.35329，I_conv 8.32491，满足预设构造检验。首批原图 T4 两组训练前余 **10,010.71 秒**，外层上限 480 GPU 秒。

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/time -f 'cpu_wall_seconds=%e exit=%x' timeout -s INT -k 5s 175s ../.venv/bin/python -B -u experiments/E0057/run.py --construct-only --b-seed 42 --temperature 4 --max-seconds 155 > .local/E0057_construct42.log 2>&1
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 475s ../.venv/bin/python -B -u experiments/E0057/run.py --b-seed 42 --temperature 4 --max-seconds 450 --resume > .local/E0057_seed42.log 2>&1
```

E0057 seed 42 两组完成，CPU 构造 29.96 秒、CUDA **143.30 GPU 秒**，均退出 0。累计 **18,932.59 秒**，余 **9,867.41 秒**。真配、错配末态为 29.38% 和 28.30%，Best 为 29.46%（79）和 28.54%（96）。真配相对 I_conv 提高 1.20 点、相对错配提高 1.08 点，通过预设重复条件。seed 1、2 均补真配和错配，复用相应已完成的 P/H/I_conv。以同一匹配规则重新 CPU 构造，再顺序训练，整个重复包外层至多 960 GPU 秒。

```bash
set -e
for b_seed in 1 2; do
    CUDA_VISIBLE_DEVICES='' /usr/bin/time -f 'cpu_wall_seconds=%e exit=%x' timeout -s INT -k 5s 175s ../.venv/bin/python -B -u experiments/E0057/run.py --construct-only --b-seed "$b_seed" --temperature 4 --max-seconds 155 > ".local/E0057_construct${b_seed}.log" 2>&1
    /usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 475s ../.venv/bin/python -B -u experiments/E0057/run.py --b-seed "$b_seed" --temperature 4 --max-seconds 450 --resume > ".local/E0057_seed${b_seed}.log" 2>&1
done
```

重复期间准备两个有具体对照的试验。[E0058](experiments/E0058/protocol.md) 补公共 BN 仿射的卷积等权点，用历史 E0012 的 22.48% 任务卷积端点作配对参照。[E0059](experiments/E0059/protocol.md) 将 E0056 的错配与另一套同支持置换做交叉，固定两层的四格边际。E0058 的 CPU 核对确认 9 卷积沿 I_conv、40 仿射为公共。E0059 的 CPU 核对确认旧对角逐项复用、两个置换在同一 44 通道上全部不同；原任务对角的局部输出误差小于 4.2e−7，两个交叉的平均逐图相对平方误差为 0.002267 和 0.002186。两组全公共退化验证通过，GPU 尚未为这两个实验启动。

### 用户暂停 · 2026-12-04 19:41

客户端目标状态为 `paused`，E0057 匹配重复已停止。seed 1 的 CPU 构造 **30.53 秒**，退出 0。真配完成 100 轮，末态 **29.83%**，第 69 轮 Best 29.99%，同种子 I_conv 末态 28.89%，差 **+0.94 点**。同 seed 错配收到 SIGINT 后从完整第 **89/100 轮**检查点退出，最近保存准确率 28.58%，当前 Best 28.61%（87）。这是中间成绩。seed 2 未启动。同一构造跨 seed 42、1 的 120 个非头状态逐项相同，B 头取各自独立公共初值。两组的保护参数都在后续训练中更新，BN 批计数分别增加 800、712。

seed 1 的整个 GPU 进程耗时 **142.09 秒**，训练入口退出 2，停止顺序批次的外层工具会话退出 143。包含中断开销后，第二周期共用 **19,074.68 GPU 秒**，余 **9,725.32 秒**，未重置预算。日志 `.local/E0057_seed1.log` 已落盘。检查点 `experiments/E0057/results/t4/b_seed_1/C_rolled/weights/progress.pth` 包含完整训练历史、模型、优化器和随机状态。CSV、Best 权重与第 89 轮检查点一致。无在跑进程。

恢复时先从 `autopaper/` 运行下列命令续训 seed 1 错配，保留原日志和已完成真配组，再按重复段的两条命令构造及运行 seed 2。完成复验后优先比较 [E0060](experiments/E0060/protocol.md) 的卷积与 BN 仿射单项。两组 CPU 已重做并逐项核对 E0057 导出，无正式 GPU 结果。E0058、E0059 的 CPU 验证通过，亦未正式起跑。

```bash
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 235s ../.venv/bin/python -B -u experiments/E0057/run.py --groups C_rolled --b-seed 1 --temperature 4 --max-seconds 215 --resume > .local/E0057_seed1_resume.log 2>&1
```

已移除两份没有进程占用的历史空锁，保留正式日志、共享锁、查询包、已完成与待恢复权重。暂停后检查未见临时文件、废弃下载、字节码或备份残留，`git diff --check` 通过。所有工作留在 `autopaper/`。

## 用户指定的 Joint 温度扫描 · 2026-12-04

[E0061](experiments/E0061/protocol.md) 单独执行 B seed 42 的 T6、T8、T12、T16 和中心化 log 概率 MSE。沿用已结算的第二周期余额 **9,725.32 GPU 秒**，本次五组整进程预留最多 720 秒。E0057 的第 89 轮检查点及其暂停决定见上节。五组从同一 E0048 T4 H 初值开始，复用 T1、T4 末轮对照 18.71%、27.71%。

CPU 已逐项核对初值 122 个张量；缓存里 50,000 个概率均严格大于零。正式进程从 `autopaper/` 启动，命令为

```bash
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 5s 715s ../.venv/bin/python -B -u experiments/E0061/run.py --resume --max-seconds 690 > .local/E0061_joint42.log 2>&1
```

五组均正常完成，训练进程 357.28 GPU 秒。随后用同一 CUDA 评估入口复核 T4 和五组末轮权重并计数配对预测，5.86 GPU 秒，两份日志退出码均为 0。本次共用 **363.14 GPU 秒**，第二周期累计 **19,437.82 秒**，余 **9,362.18 秒**。T6 末轮 28.18%，较 T4 高 0.47 点。直接 MSE 末轮 28.66%，较 T4 高 0.95 点。[七项结果与尾部精度核对](research.md#e0061--joint-的有限温度扫描与中心化-mse) · [五组原始结果](experiments/E0061/results/b_seed_42/)

计时依据为 `.local/E0061_joint42.log` 和 `.local/E0061_verify42.log`。一次性 CPU 验证产物已清理，保留五组检查点、曲线及正式日志。当前 E0061 已结束。

## Exp-1A 损失尺度对照 · 2026-12-04

[E0062](experiments/E0062/protocol.md) 使用固定 400/100 划分，B seed 42 运行七组，B seed 1、2 各运行三个主比较组。预先固定比较第 800 步。每组训练只评估查询留出集，全部末步权重齐备后统一报告官方测试准确率。开始前第二周期余额 **9,362.18 GPU 秒**。CPU 已核对三个发布包的图片和软概率逐项相同，拟合与留出行号互斥并覆盖查询池。

13 个训练组已全部正常完成，共 10,400 次 SGD。三个训练进程依次用 81.96、37.05、38.41 GPU 秒，日志为 `.local/E0062_seed{42,1,2}.log`。从 `autopaper/` 对每个种子运行 `/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 12s 1480s ../.venv/bin/python -B -u experiments/E0062/run.py train --b-seed SEED --max-seconds 1440`。其中 `SEED` 依次取 42、1、2。

在打开官方测试集之前，三种子末步留出 MSE 均值为 0.5 倍 **5.516741**、1.0 倍 **5.515183**、T6 **5.683997**。按留出规则保留原始概率的 1.0 倍作本次尺度参照，领先幅度仅 0.00156，seed 42 单独支持 0.5 倍。已核对全部 13 份末步权重在位、每组 101 个留出记录、同种子各组初始指标一致；两档概率截断均只在 seed 42 观测。

最终报告进程从 `autopaper/` 运行 `/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -s INT -k 12s 350s ../.venv/bin/python -B -u experiments/E0062/run.py report --max-seconds 320`，用时 **11.78 GPU 秒**，一次完成，退出 0。四个进程共 **169.20 GPU 秒**，第二周期累计 **19,607.02 秒**，余 **9,192.98 秒**。官方 Top-1 三种子均值为 1.0 倍 MSE **26.27%**、0.5 倍 MSE **25.62%**、T6 **25.28%**。留出选择先于官方成绩，所有组都报告预定末步。独立静态审查确认训练行号、留出 BN 模式和官方评估入口的隔离。逐组正确张数与百分比已从汇总交叉核对。[官方结果](experiments/E0062/results/official_report.json) · [配对比较](research.md#e0062--固定-400100-划分下的-mse-尺度与截断)

基础组件的 CPU 检验覆盖 400×512 岭回归与独立增广最小二乘、MSE 逐样本平移和梯度、Pre-BN 跨批总体矩及异常时移除 hook。在公共 ResNet18 上全部 20 层 BN 都有读数，60 项缓冲与诊断前逐项相同，输出也一致。两种训练损失的中断恢复均与连续 CPU 验证一致。另逐份核对了 13 份实际末态，260 个 BN 批计数相对各自初值均恰好增加 800，符合每步一次训练前向。查询、训练末态、曲线和四份计时日志保留，已移除本次空 CUDA 缓存目录，临时验证文件没有残留。

## 当前方向调整 · 2026-12-04

用户明确将主线收回到**组合初始化**：未知位置使用同种子 B 公共初值，已知位置研究如何组合公共预训练参数与 A 的可见微调参数，再用固定 1% 数据统一训练。B 任务头仍使用原独立随机初值；未知初值固定不表示后续冻结。具体定义和比较见 `program.md` 第 1、4、5 节。

下一行动：核对可复用的公共 P、直接替换 H 和简单插值参照，选择有机制依据的已知参数组合方法，导出单模型初始化并验证未知位置与 B 头未被改写，再执行同条件训练。由 Agent 自行调研具体组合算法。旧记录中的未知卷积重建、另换学习规则或查询覆盖度研究不再作为默认下一步。

本次只更新方向与指令，未启动本机实验，也未新增计算授权。保留以下两周期历史及全部 E0001–E0007 成果；恢复时先核对本机任务和最新实际成本，沿用所属周期的剩余额度，不重新发放预算、不合并其他周期余额、不重跑已完成工作。

## 第二周期已结项 · 2026-12-03

用户本次 `/goal` 授权现有本机最多 **8 GPU 小时（28,800 秒）**。本轮三个 GPU 进程顺序执行，含独立复核的全部进程墙钟共 **20.37 秒（0.00566 GPU 小时）**，未用 28,779.63 秒。新训练 0 组，新增教师查询 0 次，付费云费用 0。第一周期单独结账。启动提交为 `d4bf163`，工作区已有未提交的 E0001–E0004 成果。

E0005 已完成，八个 B 末态全部复现历史准确数。T1 三种子均发生分歧的有 301 张，三次均仅 H 判对 112 张、均仅 P 判对 61 张；在固定分歧位置的类内参照中，两个方向的期望为 55.49 和 30.75 张。独立 Astra 已核对两种参照的方差。详细数据在[原始摘要](experiments/E0005/results/summary.json)。

实际命令为 `/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -k 5s 895s ../.venv/bin/python -B -u experiments/E0005/run.py > .local/E0005.log 2>&1`。外层全进程墙钟 7.24 秒，退出 0。

[E0006](experiments/E0006/protocol.md) 完成。原始低概率质量组减高组的来源净差为 −6.04、−1.80、−2.40 个百分点，三种子方向与低档补偿预测相反。共同权重标准化后，方向保持。运行命令沿用上行计时与超时设置，脚本换为 `experiments/E0006/run.py`，日志为 `.local/E0006.log`，8.73 秒、退出 0。独立 Astra 在仅 CPU 的进程另算八个末态，原始低高差均值与 CUDA 相差 0.013 个百分点。详见[原始结果](experiments/E0006/results/summary.json)和[审阅](experiments/E0006/review.md)。

[E0007](experiments/E0007/protocol.md) 已完成。执行 `CUDA_VISIBLE_DEVICES='' /usr/bin/time -f 'cpu_wall_seconds=%e exit=%x' ../.venv/bin/python -B -u experiments/E0007/run.py > .local/E0007.log 2>&1`，CPU 墙钟 1.57 秒、退出 0。1,000 个互补划分中，同半选择的高低档质量差平均 3.679，换到另一半为 0.186。独立审阅重现全部报告指标。

独立 Astra 在同一 GPU 对 CPU 复评四格差最大的 T1 seed 1 再做配对，得到 1,011 / 900 / 759 / 7,330，与正式结果逐格相同。外层限额 300 秒，实际 4.40 秒、退出 0，日志 `.local/E0005_review_cuda.log`。原生 Sol 6.2 子 Agent 负责三个评估入口与合成小例，原生 Astra 子 Agent 负责独立推导与数值复核。[同设备核查](experiments/E0005/review.md) · [拆半核查](experiments/E0007/review.md)

**阶段决定。** 在相同的 500 对查询上，H 在部分图像上有可复现的得益，也有可复现的损失。已有模型在教师分给较少概率质量的类别上获得的平均净收益更小。互补半检验又表明，单个查询池的极端分组随图像组成变化。现有结果不足以折算查询节省量。本轮在这项有证据的判断上收束。下一步优先在完全公开的基准上独立改变同一类的查询覆盖，使用预留评估集区分类别难度与覆盖效应。[研究记录第 10 节](research.md)

三项正式聚合均已保存，没有待恢复的训练或评估进程。可在 `autopaper/` 运行 `CUDA_VISIBLE_DEVICES='' ../.venv/bin/python -B experiments/E0005/run.py --device cpu` 及对应的 E0006 入口，校验已有摘要、来源标识和计数恒等式。E0007 的原命令会从缓存重算并核验全部划分结果。研究协议各一份，每项 `review.md` 保存独立意见。

结项时已实际运行上述三个核验入口，均正常退出。独立审阅的临时脚本与临时聚合已清理，空的 CUDA 缓存目录已删除。本轮四份正式日志保留作计时依据。目录内未见字节码、临时下载或编辑器备份残留，既有输入、权重和用户未提交成果均保留。所有新增文件在 `autopaper/`，工作区未提交。

## 第一周期（已结项）

- 2026-12-03 首个自主研究周期已完成，阶段结论和最终交付核对通过。38 组训练和 1 项可信侧诊断全部完成，当前没有 GPU 训练进程或待恢复的训练组。
- 用户最初授权本机最多 8 GPU 小时、单 GPU 顺序运行。连接中断期间收到目标清除状态后停止了 seed 2；用户要求接续后从第 88 轮恢复，已用量没有重置，完成组没有重跑。
- 启动提交 `d4bf163`，启动工作区干净。全部新增与修改均在 `autopaper/`；其他目录只读，环境和原始输入未改动。当前文件未创建 Git 提交，未向外发布或同步 Notion。
- 分工：主 Agent 负责问题、推导、决策和记录；原生 Sol 6.2 实现及 CPU 定向验证，独立 Astra 审阅协议、源码边界和实际结果，Terra 6.1 只读监控长训练。使用根 `.venv`，没有新增依赖或外部推理服务。

### 有证据的结论

1. E0001 原图 T1：三个 B 种子上持续求头的 H 末态为 20.58 ± 0.31%，SGD 为 18.82 ± 0.25%，配对平均提高 1.76 点；P 平均下降 1.35 点。它是条件学习规则收益，不是新的原生初始化或普遍改善。
2. E0002/E0003 原图 T4、seed 42：H 的 SGD 27.71%，持续求头 24.49%，L² 中心约束 26.81%，mixconnect 27.33%。本轮没有得到超过该强基线的新合法方案，距 A 的 61.72% 仍有 34.01 点。查询训练指标、参数位移或来源差不能代替任务成绩。
3. E0004 `analyst_only`：完整 A 冻结特征上，同 500 对概率拟合的新头达到 61.75%，完整 A 实测 61.72%；H/P 冻结特征参照为 14.54/11.92%。这说明正确表示条件下读出可行，不证明 B 能得到该表示，也不算 B 成绩。没有向候选导出私有特征、拟合头或权重。
4. 本周期按阶段结论收束，不以用满预算为目标。下一周期优先研究合法可见算子与缺失主路径如何形成可用表示，不继续本轮求头或统一保真约束的参数网格。

完整推导、来源、指标口径、结果和限制见 [research.md](research.md)。官方测试集反复参与研究，A 与查询固定；三个 B 种子只测此场景内的随机变动。E0002/E0003 是单种子检查，不作普遍否定或独立泛化结论。

### 计算账本

| 项目 | 数值 |
|---|---:|
| 用户授权上限 | 28,800 GPU 秒（8 小时） |
| 实际累计 | **3,301.123 GPU 秒（0.9170 小时）** |
| 原额度未使用部分 | 25,498.877 秒（7.0830 小时） |
| 完成训练组 | 38 |
| 完成可信诊断 | 1 项，含三种冻结特征读出 |
| 数值失败 | 0 |
| 付费云资源 | 0 |

按正式进程的完整墙钟计费，包括构造、评估、诊断、读写和中断消耗，保守计入进程内的 CPU 工作；未并行运行 GPU 任务。只读研究与单独 CPU 验证不扣 GPU 额度。历史 21 次余额未转入。以下日志保留作原始计时依据，不把分组 summary 的时间再次叠加。

| 正式进程 | GPU 秒 | 退出与状态 | 日志（`.local/`） |
|---|---:|---|---|
| E0001 seed 42 首批 8 组 | 768.874 | 0，完成 | `E0001_seed42.log` |
| E0001 seed 42 两个固定头对照 | 171.262 | 0，完成 | `E0001_fixed42.log` |
| E0001 seed 1 八组 | 690.941 | 0，完成 | `E0001_seed1.log` |
| E0001 seed 2 中断前 | 330.437 | 2，收到目标清除后 SIGINT | `E0001_seed2.log` |
| E0001 seed 2 从 88 轮恢复 | 374.161 | 0，完成其余工作 | `E0001_seed2_resume.log` |
| E0002 seed 42 八组 | 708.562 | 工具会话 143；全部产物完整 | `E0002_seed42.log` |
| E0003 seed 42 四组 | 252.559 | 0，完成 | `E0003_seed42.log` |
| E0004 可信诊断 | 4.327 | 0，完成 | `E0004.log` |

E0002 会话 37521 返回 143 的原因未确定，未改写为正常退出。日志有完整计时，八份摘要、100 轮曲线和末态均已保存；独立 Agent 在禁用 CUDA 的 CPU 进程逐一严格加载八份原生权重，核对优化器、scheduler、RNG、曲线和诊断一致。没有因该状态码重跑已完成组。

### 执行入口与真实命令

以下命令均从 `autopaper/` 使用 `../.venv/bin/python -B -u` 执行，输出通过 shell 重定向到上表日志。E0003/E0004 使用 `exec` 替换 shell。**目前均已完成，不要照表重新训练。**

| 运行 | 脚本与参数 |
|---|---|
| CPU 制备 | `src/prepare_inputs.py --b-seed N`，N 为 42、1、2 |
| E0001 首批 | `experiments/E0001/run.py --b-seed 42 --max-seconds 3600` |
| E0001 固定头增补 | `experiments/E0001/run.py --b-seed 42 --groups H/probe_once_fixed P/probe_once_fixed --max-seconds 600` |
| E0001 匹配重复 | `experiments/E0001/run.py --b-seed N --groups H/sgd_reference P/sgd_reference H/joint P/joint H/probe_once_fixed P/probe_once_fixed H/probe_refresh P/probe_refresh --max-seconds 1200`，N 为 1、2 |
| E0001 seed 2 恢复 | 上一行 N=2 的完整命令再加 `--resume` |
| E0002 | `experiments/E0002/run.py --b-seed 42 --max-seconds 3600` |
| E0003 | `experiments/E0003/run.py --b-seed 42 --max-seconds 3600` |
| E0004 | `experiments/E0004/run.py --max-seconds 600` |
| CPU 图与聚合 | `experiments/plot_results.py E0001 E0002 E0003` |

E0001–E0003 每轮保存原生模型、优化器、scheduler、全局和 loader RNG；E0003 另存掩码 RNG。完成组保留 initial、best、last，`--resume` 验证输入与设置后跳过完成组。E0004 是一次性重建的可信诊断，只保存聚合摘要，拒绝覆盖完成结果。完整 A 仅在可信制备及 E0004 出现；合法候选只读过滤发布包。

### 产物与验证

- [E0001](experiments/E0001/protocol.md)：26 组；[独立审阅](experiments/E0001/review.md)。seed 42 的 H/P SGD 全 100 轮损失、准确率、学习率与 Exp03 完全一致；三个种子的汇总、同分取晚选模和恢复后连续曲线经独立核对。
- [E0002](experiments/E0002/protocol.md)：8 组；[独立审阅](experiments/E0002/review.md)。明确温度与额外求头的共同变化，不把来源差增大当作成功。
- [E0003](experiments/E0003/protocol.md)：4 组；[独立审阅](experiments/E0003/review.md)。中心与掩码合法边界、原生保存、梯度/BN/RNG 的 CPU 验证通过，真实位移按相同 49 项由独立 Agent 重算。
- [E0004](experiments/E0004/protocol.md)：[可信摘要](experiments/E0004/results/analyst_only/summary.json)；[独立审阅](experiments/E0004/review.md)。三次拟合先于测试加载，A 头不进拟合；双解、自由截距、来源、模式和输出边界已做 CPU 定向检查。

原始训练小型结果为 `summary.json`、`history.csv`、必要的 `diagnostics.json`；权重与三个合法发布包保留且由 Git 忽略。三张学习曲线经检查，与原始数据一致。最终全量核对 38 份摘要、连续的 100 轮记录、末态、Best、有限数值、权重存在性、图与审阅文件通过。没有把静态审阅或 CPU 恢复验证写成 GPU 独立重跑。

### 清理与下一次启动

一次性验证脚本及其全部产物已删除。八份正式日志保留为计时依据；空运行锁和字体缓存已删除，未发现 `.tmp`、`.part`、字节码或编辑器备份残留。所有正式输入、结果与权重保留。Git 变更范围仅为 autopaper，`git diff --check` 通过；没有新增环境、下载残留或私有中间量导出。最终独立审阅确认阶段结论在证据范围内，并已采纳指标表述修正。

下一次先读本文件和 `research.md`，保留现有成果，不重跑 E0001–E0004，不重置本轮账本。若提出新的候选，需说明相对本轮及历史失败路线新增了什么可检验计算关系；A 特征诊断只用于研究判断，不成为 B 的输入或监督。后续周期范围与额度遵循用户的新指令。
