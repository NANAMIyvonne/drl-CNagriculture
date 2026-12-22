# 云部署指南 · AutoDL / 阿里云

目标：将训练迁移至云服务器，释放本机资源，并通过多核并行 seeds 缩短墙钟时间。本项目模型规模小（LSTM 64→32），GPU 加速收益有限，租用多核实例并行运行 seeds 性价比最高。

配套脚本：`deploy/setup.sh`（环境初始化）、`deploy/run_parallel.sh`（并行运行与汇总）。

---

## 1. 平台选型

| 平台 | 适用场景 | 计费 | 环境 | 推荐 |
|------|----------|------|------|------|
| **AutoDL** | 间歇性实验 | 按小时，RTX 3090 ≈ ¥1.5–2.5/h | PyTorch 镜像开箱即用 | 首选 |
| 阿里云 ECS（CPU） | 长期常驻多核机 | 按量/包月，8 vCPU ≈ ¥0.5–1/h | 需自装环境 | 常驻可选 |
| 阿里云 PAI-DSW | Notebook + GPU | 按小时 | 镜像现成 | 类 AutoDL |

AutoDL 为首选：按小时计费、PyTorch 镜像免配置，GPU 实例附带约 10–16 核 CPU 与大内存，可用于并行 seeds；实验结束释放即停止计费。一次完整多种子并行实验约 1 小时，费用约 ¥2–3。

说明：提速主要来自并行 seeds（串行 3.5 h → 并行约 40–70 min），而非 GPU 单跑加速；不建议为本项目租用高端 GPU。

## 2. AutoDL 部署步骤

### 2.1 创建实例
1. 注册 autodl.com 并充值（¥10–20 可支持多次实验）。
2. 算力市场选择低价 GPU（RTX 3090/4090 或更低型号），重点关注 CPU 核数与内存。
3. 镜像选择 PyTorch 2.x / Python 3.10+ / CUDA 基础镜像。
4. 创建后于控制台获取 SSH 登录指令与密码（或使用网页终端 / JupyterLab）。

### 2.2 上传代码与数据
- 代码（二选一）：开启「学术加速」后 `git clone https://github.com/NANAMIyvonne/drl-CNagriculture.git`；或本地 scp 传输 `src/ experiments/ deploy/ requirements.txt`。
- 私有数据（不在仓库内，须单独传输）：通过控制台文件存储上传 `rowdata8.xls` 后置于项目 `data/`；或 `scp data/rowdata8.xls root@<地址>:<项目路径>/data/`。
- 目录结构须满足：`<项目>/data/rowdata8.xls`、`<项目>/src/...`。

### 2.3 初始化与运行
```bash
cd drl-CNagriculture
bash deploy/setup.sh                              # 依赖 + 数据检查 + smoke test
bash deploy/run_parallel.sh dqn "0 1 2" 100000    # 3 seed 并行，自动汇总
tail -f logs/dqn_seed*.log                        # 查看进度
```
其他算法：
```bash
bash deploy/run_parallel.sh a2c "0 1 2" 100000
bash deploy/run_parallel.sh pg  "0 1 2" 100000 2000
```

### 2.4 结果回传
```bash
scp -P <端口> root@<地址>:<项目>/runs/dqn_seed*/results.json ./runs/
scp -P <端口> -r root@<地址>:<项目>/runs/analysis ./runs/
```
或在服务器配置 GitHub SSH key 后 `git add runs/*/results.json && git commit && git push`。

### 2.5 计费管理
- 关机：停止 GPU/CPU 计费，数据盘可能保留少量费用，环境保留。
- 释放：彻底停止计费并清空数据，释放前须回传结果与数据。
- 实验结束及时关机或释放，避免空挂计费。

## 3. 阿里云 ECS 部署（常驻多核 CPU）

1. 选购 8/16 vCPU CPU 型实例（无需 GPU），Ubuntu 22.04，按量付费，安全组放行 SSH(22)。
2. SSH 登录后执行：
   ```bash
   sudo apt-get update && sudo apt-get install -y python3-pip python3-venv fonts-noto-cjk
   git clone https://github.com/NANAMIyvonne/drl-CNagriculture.git   # 连接不稳则改用 scp
   cd drl-CNagriculture
   # 上传 data/rowdata8.xls 至 data/
   bash deploy/setup.sh
   bash deploy/run_parallel.sh dqn "0 1 2" 100000
   ```
3. 国内 ECS 访问 GitHub 可能不稳定，代码与数据建议优先 scp 传输。

## 4. 命令速查

| 目的 | 命令 |
|------|------|
| 初始化 | `bash deploy/setup.sh` |
| 并行 DQN 3 seed | `bash deploy/run_parallel.sh dqn "0 1 2" 100000` |
| 查看进度 | `tail -f logs/dqn_seed*.log` |
| 汇总已有结果 | `python -I src/multi_seed.py --algo dqn --seeds 0 1 2 --summary-only` |
| 生成图表 | `python -I src/full_analysis.py` |
| 查询核数 | `nproc` |

## 5. 成本估算（AutoDL 参考）

| 任务 | 并行墙钟 | 约费用 |
|------|----------|--------|
| DQN 3 seed × 2 窗 | 40–70 min | ¥1–3 |
| 三算法全跑 | 1.5–2 h | ¥3–6 |
| 一组消融对照（×2） | 1–1.5 h | ¥2–4 |

价格为量级参考，以平台实时报价为准。