#!/usr/bin/env bash
# 云服务器环境初始化（AutoDL / 阿里云 ECS 通用）
# 用法: bash deploy/setup.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "== Python 版本 =="
python --version

echo "== 安装依赖（torch 若镜像已带会跳过）=="
pip install -r requirements.txt

echo "== 中文字体（图表用，可选；无 sudo 自动跳过）=="
if command -v apt-get >/dev/null 2>&1; then
  (sudo apt-get update -y && sudo apt-get install -y fonts-noto-cjk) \
    || echo "字体安装跳过（无 sudo 权限可忽略，仅影响图内中文显示）"
fi

echo "== 检查私有数据 =="
if [ -f data/rowdata8.xls ]; then
  echo "数据就位: data/rowdata8.xls"
else
  echo "!! 缺数据：请把 data/rowdata8.xls 上传到 $ROOT/data/ 后再训练"
fi

echo "== Smoke test（seed99 / 3000 steps，不污染正式 seed0/1/2）=="
python -I -c "import sys; sys.path.insert(0,'src'); from train import run_experiment; run_experiment(seed=99, total_steps=3000)"

echo "== 初始化完成。下一步: bash deploy/run_parallel.sh dqn '0 1 2' 100000 =="