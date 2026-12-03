# E0005 独立复评

审阅者另写 CPU 入口，禁用 CUDA、设置两个运算线程。入口直接读取 CIFAR-100 官方测试文件，复用原评估变换、模型结构和 batch 64，对八份末轮 B 权重分别完成一次 FP32 前向。以整数编码四格，自行计算交集及两个参照的阶乘矩，逐类以有理数累加。独立计算没有调用 E0005 的统计代码。

| 配对 | 正式 CUDA 四格 | 独立 CPU 四格 |
|---|---|---|
| T1 seed 42 | 998 / 873 / 760 / 7369 | 998 / 874 / 761 / 7367 |
| T1 seed 1 | 1011 / 900 / 759 / 7330 | 1013 / 902 / 756 / 7329 |
| T1 seed 2 | 1002 / 862 / 771 / 7365 | 1002 / 861 / 770 / 7367 |
| T4 seed 42 | 1419 / 1352 / 653 / 6576 | 1419 / 1353 / 653 / 6575 |

四格按共同正确、仅 H 正确、仅 P 正确、共同错误排序。两种设备的所有格数相差最多 4 张，T1 三组净差最多相差 0.05 个百分点。正式计数以复现历史边际的 CUDA 摘要为准。没有保存逐图输出或定位差异样本。

| 三种子交集 | CUDA / CPU 观测 | CPU 类内参照均值 ± 标准差 | CPU 固定分歧参照均值 ± 标准差 |
|---|---:|---:|---:|
| 正确性均有分歧 | 301 / 300 | 81.8162 ± 8.2419 | 位置已固定 |
| 全部仅 H 正确 | 112 / 112 | 14.1415 ± 3.6323 | 55.4778 ± 5.9890 |
| 全部仅 P 正确 | 61 / 61 | 8.8800 ± 2.8845 | 30.4832 ± 4.7028 |

三组两两组合中，前两组的三项交集计数均完全重现；seed 1 与 2 的 CPU 分歧交集和仅 P 交集各少一张。固定分歧后两方向的三重交集仍高于参照，观察在两个设备上均成立。类内难度与共同训练条件仍可同时影响多个种子。参照标准差仅刻画协议所定义的随机置换。

运行前另以小集合独立穷举校验。第一参照 144 种配置的均值与方差为 3/4、17/48；第二参照 54 种配置为 2/9、14/81。空池、单点交集、空方向和全方向的计算均符合边界。复评直接使用已有 B 状态，未访问完整 A、训练或增加查询。

## 同设备复核

选取跨设备差异最大的 T1 seed 1，审阅者用独立计数代码在原 CUDA 设备顺序复评 H、P。四格为 1011 / 900 / 759 / 7330，与正式 CUDA 结果逐格一致。H 正确 1911 张，P 正确 1770 张。在这一对模型上，独立实现切回相同设备后，CPU 复评中的计数偏差消失。其他三个配对未做同设备独立复评。

从 autopaper/ 执行下列命令，整进程耗时 4.40 秒，退出码 0。日志保留在 .local/E0005_review_cuda.log，临时入口按约定清理。

```sh
/usr/bin/time -f 'wall_seconds=%e exit=%x' timeout -k 5s 295s env CUDA_CACHE_PATH=.local/cache/cuda TORCH_HOME=.local/cache/torch CUBLAS_WORKSPACE_CONFIG=:4096:8 ../.venv/bin/python -B .local/review_cuda_pair.py > .local/E0005_review_cuda.log 2>&1
```

重建临时入口的步骤如下：

1. 读取根项目 dataset/raw/c100/cifar-100-python/test 的 data 与 fine_labels。按原顺序排列 CHW 的 32×32 RGB 像素，转为 PIL 图像，使用 exp.01_train_base.train.build_transforms("c100")[1] 变换后堆叠并转入 CUDA。
2. 使用 models.build.MODELS["resnet18"] 的工厂和包装器，以 weights=None、num_classes=100 构建原生网络。设 FP32、eval、两个 CPU 线程、确定性算法、cuDNN deterministic 开启、benchmark 关闭。保留默认 TF32，本次实测矩阵乘法关闭、cuDNN 开启。
3. 依次严格加载 experiments/E0001/results/b_seed_1/ 下 H/sgd_reference 和 P/sgd_reference 的 weights/last.pth 中的 state_dict。在 inference_mode 中按顺序切为 64 张一批，取每行 argmax，与真实标签比较得布尔 h、p。以 numpy.bincount(2*h.astype(int)+p,minlength=4)[::-1] 得四格。
