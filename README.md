# 深度强化学习交易复现 · 中国农产品期货

> 复现论文 **Zhang, Zohren, Roberts (2019/2020), _Deep Reinforcement Learning for Trading_**
> （[arXiv:1911.10107](https://arxiv.org/abs/1911.10107)，发表于 _Journal of Financial Data Science_）。
> 原文用美股期货，本仓库把同一套方法迁移到 **中国 8 个农产品期货** 上，并在此基础上做优化尝试。

这是一个**研究复现 + 优化实验**仓库，不是实盘交易系统。所有结果均为样本外回测，仅供学术讨论。

---

## 1. 当前进展

| 阶段 | 内容 | 状态 |
|------|------|------|
| **M0–M6 基线复现** | DQN / Policy Gradient / A2C 三算法实现、训练、评估、多 seed、可视化、正式报告 | 完成 |
| **V1 优化（P0 降换手）** | Q 值死区 / 奖励塑形 / 最小持仓期 三组对照实验 | 完成 |
| **v1.1 正确性修复** | 核实并修复 issue #2 所指问题（PG 损失广播、A2C 密度偏差、窗口边界），回归测试通过 | 修复完成；W1/W2/V1 复验全部完成（DQN 三种子、A2C/PG 单种子） |
| V2+ 后续优化 | Regime 自适应、品种筛选等（以修正后 DQN 为对象） | 规划中 |

**基线已冻结（baseline v1.0 不再改动）**，所有优化以独立版本记录在 `runs/v1_turnover/` 与 `experiments/`，便于对照。

---

## 2. 核心结果

### 2.1 基线（DQN，Window 1，3 seeds 均值 ± std）

| 交易成本 | Sharpe | 说明 |
|---------|--------|------|
| 0 bp | **1.205 ± 0.088** | 理论上限 |
| 5 bp | **0.662 ± 0.082** | 机构级成本，仍盈利 |
| 11.1 bp | 0 | **盈亏平衡点** |
| 20 bp | −0.962 ± 0.098 | 原文训练成本，亏损 |

- **算法排序 DQN ≫ A2C ≫ PG，与原文一致。** DQN 是唯一在 5 bp 下正 Sharpe 的策略。
- **γ=0.3 的合理性得到验证**：γ=0.9 峰值略高，但跨 seed 标准差是 γ=0.3 的 **8 倍**（0.680 vs 0.088）。弱信号数据上短视策略更稳。
- 主要成本来源是**换手率**（年化 67.9），毛利的一半被交易成本吞噬 → 这是 V1 优化的切入点。

### 2.2 V1 优化推荐方案：Q 值死区（Hysteresis）

推理时仅当 `Q(最优动作) − Q(当前持仓) > δ` 才切换，**无需重训**：

| 方案 | Sharpe @5bp | Std | 需重训 | 判定 |
|------|-------------|-----|--------|------|
| Baseline | 0.662 | 0.082 | — | 参照 |
| **死区 δ=0.001** | **0.805** | **0.078** | **否** | **推荐（+21.6%）** |
| 奖励塑形 λ=0.003 | 0.782 | 0.231 | 是 | 方差过大 |
| 最小持仓期 | 0.035 | — | 否 | 不推荐（摧毁 alpha） |

**关键洞察**：死区只减少了 **11%** 的方向切换，却带来 **47%** 的 Sharpe 提升（单 seed）——被消除的翻转几乎全是 Q 值接近时的**噪声决策**，而非有效交易。机制是「过滤噪声」而非「减少交易」。

详见 [`runs/v1_turnover/README.md`](runs/v1_turnover/README.md)。

---

## 3. 数据

- **8 个合约**：豆一、豆二、豆粕、豆油、玉米、棕榈油、白糖、菜油。
- **区间**：2007-10-29 ~ 2026-12-18，共 **4654 个交易日**。
- **特性**：日频、**均值回复**为主（与原文美股的趋势性不同），这是很多结论差异的根源。
- **扩展窗口回测**：
  - Window 1：训练 2007–2013 → 测试 2013–2018
  - Window 2：训练 2007–2018 → 测试 2018–2026
- 原始行情为钢联 `.xls`，含主力合约换月跳空，代码自动做**比率复权**（`src/data_adapter.py`）。

> **原始数据与模型权重不随仓库分发**（数据私有、权重体积大）。`.gitignore` 已排除 `data/`、`*.pt`、论文 PDF。
> 朋友如需重跑，请自备同格式数据（见 §5.2），权重可由训练脚本重新生成。

---

## 4. 目录结构

```
deep_reinforcement/
├── README.md                         # 本文件
├── requirements.txt                  # 依赖
├── config.yaml                       # 复现配置：论文硬参数 + 决策默认值
├── 复现报告_DRL_for_Trading_Baseline.md   # ★ 正式复现报告（含全部图表）
├── 复现计划_DRL_for_Trading.md            # 复现计划与决策记录
├── 论文精读_1911.10107_DRL_for_Trading.md # 论文逐节精读笔记
├── 前置知识速成_DRL交易论文.md            # 背景知识速成
├── 版本说明_V1_死区降换手.md              # ★ V1 优化版本说明（改动/结果/局限）
├── 优化路线图_统一执行清单.md             # ★ 下一阶段优化执行清单（去重排优先级）
│
├── other_arti/                       # 外部论文探索笔记（PDF 不入库）
│
├── src/                              # 核心实现
│   ├── data_adapter.py               #   读 xls + 换月跳空检测 + 比率复权
│   ├── features.py                   #   9 维特征（收益/MACD/RSI/波动率）
│   ├── env.py                        #   交易环境（式 4 奖励，波动率目标仓位）
│   ├── networks.py                   #   LSTM + Dueling/Actor/Critic 网络
│   ├── agents/{dqn,pg,a2c}.py        #   三种 RL 智能体
│   ├── train.py / train_pg_a2c.py    #   训练循环（pending-buffer 对齐延迟奖励）
│   ├── evaluate.py / baselines.py    #   指标 + 等权组合 + 基线策略
│   ├── multi_seed.py                 #   多 seed 驱动
│   └── full_analysis.py              #   汇总图表生成
│
├── experiments/
│   └── v1_turnover_penalty.py        # V1-B 奖励塑形训练脚本（独立于基线）
│
├── scripts/
│   └── validate_v11.py               # v1.1 修正后验证驱动（单窗、不覆盖基线）
│
├── tests/
│   └── test_v11_fixes.py             # v1.1 正确性修复回归测试
│
└── runs/
    ├── analysis/                     # ★ 图表 + 指标 CSV（随仓库分发）
    │   ├── fig1_cost_sensitivity.png #   成本敏感性
    │   ├── fig2_boxplot.png          #   逐合约箱线图
    │   ├── fig3_algorithm_comparison.png
    │   ├── fig4_gamma_ablation.png   #   γ 消融
    │   ├── per_contract/*.png        #   8 张分品种全期时间线图
    │   └── *.csv                     #   原始指标表
    ├── {dqn,a2c,pg}_seed{0,1,2}/results.json   # 各 seed 结果（权重已排除）
    └── v1_turnover/                  # ★ V1 优化实验记录
        ├── README.md                 #   完整实验日志与结论
        ├── expA_hysteresis.json      #   死区单 seed 扫描
        ├── expA_multiseed.json       #   死区 3-seed 验证
        └── v1_lam*_seed*/results.json
```

---

## 5. 快速开始

### 5.1 安装

```bash
pip install -r requirements.txt
```

CPU 即可，无需 GPU。DQN 单 seed 单窗口约 100k steps，本机约 30–35 分钟。

### 5.2 准备数据

仓库不含行情。请准备 `data/rowdata8.xls`，格式为：

- 前 2 行为表头说明（代码 `skiprows=2` 跳过）；
- 第 1 列日期，其后 8 列依次为 **豆一、豆二、豆粕、豆油、玉米、棕榈油、白糖、菜油** 的收盘价；
- 日期可解析为 `datetime`，价格为数值。

代码会自动前向填充孤立缺失值、检测换月跳空并做比率复权。

### 5.3 运行

```bash
# 多 seed 基线（DQN/A2C/PG，seeds 0/1/2）
python src/multi_seed.py --algo all --seeds 0 1 2

# 只跑 DQN
python src/multi_seed.py --algo dqn --seeds 0 1 2 --steps 100000

# 生成汇总图表（成本敏感性 / 箱线图 / 算法对比 / γ 消融）
python src/full_analysis.py

# V1-B 奖励塑形训练（独立脚本，不改基线）
python experiments/v1_turnover_penalty.py --lambda 0.003 --seed 0 --train-bp 0.002
```

结果写入 `runs/<algo>_seed<s>/results.json`，图表写入 `runs/analysis/`。

> 中文图表依赖系统中文字体（Windows 自带 Microsoft YaHei）。Linux/macOS 若无中文字体，图内中文会显示为方框，需自行安装并修改 `full_analysis.py` 的字体设置。

---

## 6. 文档导航（建议按此顺序阅读）

**复现与结果**
1. **[复现报告](复现报告_DRL_for_Trading_Baseline.md)** — 核心。方法、数据、关键修复、全部结果图表、分品种分析、结论与优化方向。
2. **[V1 版本说明](版本说明_V1_死区降换手.md)** — 死区降换手的改动、机制、多 seed 结果与局限。
3. **[v1.1 正确性修复说明](版本说明_v1.1_正确性修复.md)** — 对 issue #2 的逐条核实、修复改动、回归测试与复验计划。
4. **[V1 实验日志](runs/v1_turnover/README.md)** — 降换手三组对照实验的完整记录。

**规划与外部参考**
5. **[优化路线图](优化路线图_统一执行清单.md)** — 下一阶段执行清单，合并报告 §8 与外部探索，去重排优先级。
6. **[外部探索笔记](other_arti/)** — 两篇 LSTM+PPO 组合优化论文的可借鉴点与证据强度评估。
7. **[复现计划](复现计划_DRL_for_Trading.md)** — 复现前的决策记录。

**背景与配置**
8. **[论文精读](论文精读_1911.10107_DRL_for_Trading.md)** / **[前置知识速成](前置知识速成_DRL交易论文.md)** — 原文拆解与背景补充。
9. **[config.yaml](config.yaml)** — 硬参数与决策默认值一览。

---

## 7. 复现要点与已知差异

- **延迟奖励对齐**：`env.step(a_t)` 返回的是 `a_{t-1}` 的奖励（延迟一步）。训练用 pending-buffer 对齐，否则信用分配错位。这是复现中最关键的语义。
- **波动率目标仓位**：仓位按 `σ_tgt/σ_t` 缩放（`σ_tgt = 0.01×p_{t-1}`），不是固定 1 手；奖励归一化到收益率单位（除以 `close[t-1]`）。
- **两处关键 bug 修复**（详见报告 §4）：奖励单位归一化（`src/env.py`）、PG 信用分配偏移（`src/train_pg_a2c.py`）。修复前 DQN 全负 Sharpe，修复后 1.2@0bp。
- **与原文的差异**：本数据均值回复、品种异质性大（8 个合约中 4 正 4 负），且存在 **regime 依赖**——同一品种在 W1/W2 表现可能反转（如棕榈油 W1 亏、W2 赚）。原文趋势性美股上更稳。

---

## 8. 后续优化方向

| 优先级 | 方向 | 动机 |
|--------|------|------|
| **P0** | Regime 识别 / 自适应 | 分品种图显示策略无 regime 适应能力，品种间表现反转 |
| P1 | 品种筛选 / 加权 | 8 合约异质性大，等权未必最优 |
| P2 | 更稳的降换手训练 | λ 塑形均值提升但跨 seed 方差大，需更稳的正则 |

---

## 引用

```bibtex
@article{zhang2020deep,
  title   = {Deep Reinforcement Learning for Trading},
  author  = {Zhang, Zihao and Zohren, Stefan and Roberts, Stephen},
  journal = {The Journal of Financial Data Science},
  year    = {2020},
  note    = {arXiv:1911.10107}
}
```

> 本仓库为学术复现，不构成任何投资建议。