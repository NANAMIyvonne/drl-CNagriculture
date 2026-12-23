"""v1.1 single-seed validation: Window 1 only, full budget, same protocol as baseline.

Isolates the correctness-fix effect (no step-count change vs baseline).
Reports Sharpe @20bp (training cost, comparable to old PG/A2C) and @5bp (DQN headline).
Saves to runs/v11_validate/ (does NOT overwrite baseline runs/).

Usage:
  python -I scripts/validate_v11.py --algo pg  --episodes 2000
  python -I scripts/validate_v11.py --algo dqn --steps 100000
  python -I scripts/validate_v11.py --algo a2c --steps 100000
"""
import sys
import json
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from data_adapter import adapt
from features import compute_all_features
from env import TradingEnv
from train import get_windows, set_seed, train_dqn_window, evaluate_agent
from train_pg_a2c import (train_pg_window, train_a2c_window,
                          evaluate_discrete, evaluate_continuous)
from agents.dqn import DQNConfig
from agents.pg import PGConfig
from agents.a2c import A2CConfig
from evaluate import metrics, equal_weight_portfolio, vol_target_scale

BASE = Path(__file__).parent.parent


def eval_at(agent, algo, clean, feats, w, bp):
    envs = {c: TradingEnv(clean[c], feats[c], bp=bp, discrete=(algo != 'a2c'))
            for c in clean.columns}
    if algo == 'dqn':
        rew = evaluate_agent(agent, envs, w['train_end_idx'] + 1, w['test_end_idx'])
    elif algo == 'pg':
        rew = evaluate_discrete(agent, envs, w['train_end_idx'] + 1, w['test_end_idx'])
    else:
        rew = evaluate_continuous(agent, envs, w['train_end_idx'] + 1, w['test_end_idx'])
    port = equal_weight_portfolio(rew)
    port = vol_target_scale(port, target_ann_vol=1.0)
    return metrics(port)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', choices=['dqn', 'pg', 'a2c'], required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=100000)
    ap.add_argument('--episodes', type=int, default=2000)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    set_seed(args.seed)

    clean, _ = adapt(BASE / 'data' / 'rowdata8.xls')
    feats = compute_all_features(clean)
    w = get_windows(clean.index)[0]  # Window 1 only
    print(f"=== v1.1 validate | {args.algo} seed{args.seed} | W1 "
          f"train~{w['train_end'].date()} test~{w['test_end'].date()} ===", flush=True)

    train_envs = {c: TradingEnv(clean[c], feats[c], bp=0.002,
                                discrete=(args.algo != 'a2c')) for c in clean.columns}
    t0 = time.time()
    if args.algo == 'dqn':
        agent = train_dqn_window(train_envs, w['train_end_idx'], DQNConfig(),
                                 total_steps=args.steps)
    elif args.algo == 'pg':
        agent = train_pg_window(train_envs, w['train_end_idx'], PGConfig(),
                                total_episodes=args.episodes)
    else:
        agent = train_a2c_window(train_envs, w['train_end_idx'], A2CConfig(),
                                 total_steps=args.steps)
    train_s = time.time() - t0

    out = {'algo': args.algo, 'seed': args.seed, 'window': 1,
           'train_seconds': round(train_s, 1)}
    for bp, tag in [(0.002, '20bp'), (0.0005, '5bp')]:
        m = eval_at(agent, args.algo, clean, feats, w, bp)
        out[tag] = {k: float(v) for k, v in m.items()}
        print(f"  @{tag}: Sharpe={m['Sharpe']:.3f} E(R)={m['E(R)']:.3f} "
              f"MDD={m['MDD']:.3f}", flush=True)

    out_dir = BASE / 'runs' / 'v11_validate'
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f'{args.algo}_seed{args.seed}_w1.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"  train_time={train_s:.0f}s saved -> runs/v11_validate/{args.algo}_seed{args.seed}_w1.json",
          flush=True)


if __name__ == '__main__':
    main()