"""Compare all algorithms against baselines. Run after training completes."""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from data_adapter import adapt
from baselines import run_baselines
from evaluate import metrics, equal_weight_portfolio, vol_target_scale


def load_results(run_dir: Path) -> dict:
    p = run_dir / 'results.json'
    if p.exists():
        with open(p, encoding='utf-8') as f:
            return json.load(f)
    return {}


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    base = Path(__file__).parent.parent

    clean, _ = adapt(base / 'data' / 'rowdata8.xls')

    # baselines on full test period (window 2 test: 2018-10-25 ~ 2026-12-18)
    print("=== Baselines (full period, bp=20, vol-scaled) ===\n")
    baseline_results = {}
    for strat in ['long_only', 'sign_mom', 'macd']:
        all_r = {}
        for col in clean.columns:
            rewards = run_baselines(clean[col], bp=0.0020)
            all_r[col] = rewards[strat]
        port = equal_weight_portfolio(all_r)
        port_scaled = vol_target_scale(port, target_ann_vol=1.0)
        m = metrics(port_scaled)
        baseline_results[strat] = m
        print(f"  {strat:12s}: Sharpe={m['Sharpe']:.3f}  E(R)={m['E(R)']:.3f}  MDD={m['MDD']:.3f}")

    # RL results
    print("\n=== RL Agents (100k steps / 200 episodes, seed=0) ===\n")
    rl_results = {}
    for algo, dirname in [('DQN', 'dqn_seed0'), ('A2C', 'a2c_seed0'), ('PG', 'pg_seed0')]:
        r = load_results(base / 'runs' / dirname)
        if r:
            rl_results[algo] = r
            for w, m in r.items():
                print(f"  {algo:4s} {w}: Sharpe={m['Sharpe']:.3f}  "
                      f"E(R)={m['E(R)']:.3f}  MDD={m['MDD']:.3f}")
        else:
            print(f"  {algo:4s}: no results yet")

    # summary table
    print("\n=== Summary: Window 2 Sharpe Comparison ===\n")
    print(f"  {'Strategy':<14s} {'Sharpe':>8s}")
    print(f"  {'-'*24}")
    for name, m in baseline_results.items():
        print(f"  {name:<14s} {m['Sharpe']:>8.3f}")
    for algo, r in rl_results.items():
        if 'window2' in r:
            print(f"  {algo:<14s} {r['window2']['Sharpe']:>8.3f}")


if __name__ == '__main__':
    main()