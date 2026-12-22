#!/usr/bin/env bash
# 并行跑多个 seed（每 seed 一个独立进程），跑完自动汇总。
# 用法:
#   bash deploy/run_parallel.sh dqn "0 1 2" 100000        # DQN/A2C，按 steps
#   bash deploy/run_parallel.sh pg  "0 1 2" 100000 2000   # PG，按 episodes(第4参)
#   bash deploy/run_parallel.sh a2c "0 1 2" 100000
set -euo pipefail
ALGO="${1:-dqn}"
SEEDS="${2:-0 1 2}"
STEPS="${3:-100000}"
EPISODES="${4:-2000}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p runs logs

# 每进程线程数 = 总核数 / 并行进程数，避免线程超订
NPROC=$(echo $SEEDS | wc -w)
CORES=$(nproc)
THREADS=$(( CORES / NPROC ))
[ "$THREADS" -lt 1 ] && THREADS=1
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS

echo "== 并行 $ALGO | seeds=$SEEDS | 核数=$CORES | 每进程线程=$THREADS =="
pids=()
for s in $SEEDS; do
  log="logs/${ALGO}_seed${s}.log"
  if [ "$ALGO" = "pg" ]; then
    nohup python -I src/multi_seed.py --algo pg --seeds "$s" --episodes "$EPISODES" > "$log" 2>&1 &
  else
    nohup python -I src/multi_seed.py --algo "$ALGO" --seeds "$s" --steps "$STEPS" > "$log" 2>&1 &
  fi
  pids+=($!)
  echo "[launch] seed=$s pid=$! log=$log"
done

echo "== 等待全部完成（实时看进度: tail -f logs/${ALGO}_seed*.log）=="
fail=0
for pid in "${pids[@]}"; do
  wait "$pid" || fail=1
done
if [ "$fail" -eq 0 ]; then echo "[done] 全部 seed 完成"; else echo "[warn] 有进程失败，请查 logs/"; fi

echo "== 汇总 =="
python -I src/multi_seed.py --algo "$ALGO" --seeds $SEEDS --summary-only