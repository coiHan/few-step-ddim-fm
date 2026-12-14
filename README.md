# DDIM 与流匹配少步采样中的尺度收缩与边界误差

同样的网络调用预算下，整体分布更接近目标，是否意味着落到错误区域的点更少？在双月和棋盘格上，比较连续噪声水平训练的噪声预测器配合确定性 DDIM，以及直线条件流匹配配合 Euler。两者均为独立训练的小型 MLP。

![左起依次为目标分布、DDIM 轨迹与结果、FM 轨迹与结果](figures/paths.png)

## 主要观察

在棋盘格的 8 步实验中，FM 的平均多尺度 MMD² 较小，DDIM 生成的无效点更少。有效格中，中心正方形的面积占 25%。DDIM 落在中心的有效点过多，说明低无效率本身不保证密度均匀。

| 8 步棋盘格，5 种子均值 | DDIM | FM |
|---|---:|---:|
| MMD² × 1000 ↓ | 7.81 | 5.18 |
| 白格或棋盘外 ↓ | 20.51% | 28.30% |
| 有效点中落在格心的比例，目标 25% | 51.16% | 39.62% |
| 每批 2,048 点的耗时，毫秒 | 6.72 | 6.57 |

![两项分布误差以及无效率随网络调用次数变化](figures/curves.png)

## 复现

实测环境为 Apple M5、macOS、Python 3.12.16、PyTorch 2.15.0 和单线程 CPU。生成数据完全由代码定义，不需要下载数据集或使用 GPU。依赖版本见 requirements.txt。不同 PyTorch 版本、架构、数学库与系统负载会影响结果或计时。

在仓库根目录执行以下命令创建独立环境。若已激活含依赖的 Python 环境，可跳过环境创建和安装。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
```

仓库已经包含 20 份指数滑动平均权重和实验记录。以下两条命令可直接核查结果并重新制图。verify.py 仅核查已有文件，figures.py 会更新 figures 目录。

```bash
python verify.py
python figures.py
```

需要从头训练时，在单独的工作副本中依次运行下列命令。脚本会替换同名权重、原始数据、计时和图表。评估时应尽量避免运行其他计算任务。

```bash
python experiment.py
python evaluate.py
python diagnostics.py
python correction.py
python verify.py
python figures.py
```

## 配对设计

- 每个数据集、每种方法使用种子 11、22、33、44、55。每对网络共享初始化、样本、噪声和训练时间。数据流种子为 1000 加模型种子，主评估为 2000 加模型种子，探索性尺度校正实验为 3000 加模型种子。
- 模型为 9 → 128 → 128 → 128 → 2，SiLU 激活，共 34,562 个参数。输入为二维位置、时间和三组正余弦时间特征。Adam 每步使用 256 样本，共 8,000 步。初始学习率 0.002，余弦退火至 0.0001，EMA 衰减率为 0.995。
- 生成时间 t 从 0 走向 1。DDIM 用角度 (1−t) arccos(0.05) 的余弦和正弦作为数据与噪声权重，以纯高斯近似起点。直线 FM 权重为 (t, 1−t)，目标是样本减去噪声。不使用最优传输配对、再整流或蒸馏。
- 两个采样器每步恰好调用一次网络。均匀网格使用 1、2、4、8、16、32、64 次调用。对每个预算预热 2 次，交错测量 9 次，取中位数后跨种子平均。计时包含时间网格和采样更新，排除预先生成的输入、核计算和绘图。
- MMD² 采用含对角项的有偏估计，各带宽的高斯核等权平均。带宽为 0.1、0.25、0.5、1、2。每组生成和参考样本各 2,048 个。表中 sd 为五个模型种子间的样本标准差，不是标准误。
- 时间网格消融取 u=i/K，t=u+λu(1−u)。early、uniform、late 对应 λ 为 −0.75、0、0.75。非均匀网格只做质量对照，未记录延时。
- 高斯特例下，写 c(t) 为数据、噪声两个权重组成的向量。精确的条件回归给出一步状态乘数 c(s)·c(t)/‖c(t)‖²。相对于目标标准差比例，这一步多乘了系数向量夹角的余弦。step 每步除以该余弦，end 仅在终点除以所有余弦的乘积。两者均无额外网络调用。真实非高斯目标没有精确恢复保证。

## 文件与检查

| 文件 | 内容 |
|---|---|
| experiment.py | 数据生成、两种回归标签、共享结构和训练循环 |
| evaluate.py | 采样器、时间网格、核距离、计时和汇总 |
| diagnostics.py | 用独立距离实现核对各带宽，分解白格、棋盘外与格心比例 |
| correction.py | 在新样本上比较未校正、末端和逐步校正 |
| test_experiment.py | 分布矩、监督标签、精确调用次数、高斯解析解、MMD 和临时训练检查 |
| verify.py | 从权重重算 4、8、16 步的 360 组结果，核查原始计时与汇总 |
| results/training/ 和 results/weights/ | 每 200 步的训练记录及最终 EMA 权重，文件名含数据集、方法和种子 |
| results/metrics.csv 和 summary.csv | 260 组主实验与时间网格结果及其汇总。rms128 为同模型同起点相对均匀 128 步终点的均方根距离 |
| results/timings.csv 和 reference.csv | 1,260 个原始耗时与两批独立真实样本的对照 |
| results/bandwidth*.csv 和 cells*.csv | 棋盘格各带宽的误差与格内、格外统计 |
| results/correction*.csv | 180 组独立测试批次的尺度校正对照及汇总 |
| figures/ | 实验图的 PDF 与 PNG 两种格式 |

所有 CSV 的 mmd2 是未乘 1000 的平方误差，leak、white、outside、center_valid 是 0 到 1 的比例。spread 为两维总体方差均值的平方根。空值表示该组合未测或该指标不适用。

## 参考与说明

本项目使用 OpenAI Codex 辅助设计实验、编写和调试代码、执行实验、制图与撰写说明。所列数值来自实际运行记录。分析范围限于本项目的模型、合成数据与推理配置。

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) 和 [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) 和 [Rectified Flow](https://arxiv.org/abs/2209.03003)
- [A Kernel Two-Sample Test](https://jmlr.org/papers/v13/gretton12a.html) 和 [Align Your Steps](https://proceedings.mlr.press/v235/sabour24a.html)
- [Fewer Steps, Better Plans](https://arxiv.org/abs/2611.36153) 和 [Inference-Time Self-Aligned Drift](https://arxiv.org/abs/2612.11580)
