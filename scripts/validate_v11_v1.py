"""v1.1 V1 dead-band revalidation: corrected DQN W1 + inference hysteresis scan.

Trains corrected DQN on W1 (or loads saved weights), then scans the V1 dead-band
threshold at inference @5bp, same protocol as the original expA (runs/v1_turnover).
delta=0 must reproduce the plain greedy baseline (protocol self-check).

Usage:
  python -u -I scripts/validate_v11_v1.py --seed 0 --save-weights runs/v11_validate/dqn_seed0_w1.pt
  python -u -I scripts/validate_v11_v1.py --seed 0 --weights runs/v11_validate/dqn_seed0_w1.pt
"""
import sys
import json
import time
import argparse
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from data_adapter import adapt
from features import compute_all_features
from env import TradingEnv
from train import get_windows, set_seed, train_dqn_window
from agents.dqn import DQNAgent, DQNConfig
from evaluate import metrics, equal_weight_portfolio, vol_target_scale

BASE = Path(__file__).parent.parent
DELTAS = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01]


def evaluate_deadband(agent, envs, test_start_idx, test_end_idx, delta):
    """Greedy with hysteresis: switch only if Q[best]-Q[current] > delta."""
    agent.online.eval()
    rewards = {}
    switches = 0
    for name, env in envs.items():
        state = env.reset()
        while env.t < test_start_idx and env.t < len(env.close) - 1:
            state, _, done, _ = env.step(1)
            if done:
                break
        current = 1  # flat, consistent with fast-forward action
        ep_rewards, ep_dates = [], []
        while env.t <= test_end_idx:
            with torch.no_grad():
                s = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                q = agent.online(s)[0]
            best = int(q.argmax().item())
            if best != current and float(q[best] - q[current]) > delta:
                current = best
                switches += 1
            state, reward, done, _ = env.step(current)
            ep_rewards.append(reward)
            ep_dates.append(env.dates[env.t - 1])
            if done:
                break
        rewards[name] = pd.Series(ep_rewards, index=ep_dates, name=name)
    agent.online.train()
    return rewards, switches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=100000)
    ap.add_argument('--weights', help='load existing DQN weights (skip training)')
    ap.add_argument('--save-weights', help='save trained weights for reuse')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    set_seed(args.seed)

    clean, _ = adapt(BASE / 'data' / 'rowdata8.xls')
    feats = compute_all_features(clean)
    w = get_windows(clean.index)[0]
    print(f"=== v1.1 V1 revalidate | dqn seed{args.seed} | W1 "
          f"train~{w['train_end'].date()} test~{w['test_end'].date()} ===", flush=True)

    t0 = time.time()
    if args.weights:
        agent = DQNAgent(DQNConfig())
        agent.load(args.weights)
        print(f"  loaded weights {args.weights}", flush=True)
    else:
        train_envs = {c: TradingEnv(clean[c], feats[c], bp=0.002, discrete=True)
                      for c in clean.columns}
        agent = train_dqn_window(train_envs, w['train_end_idx'], DQNConfig(),
                                 total_steps=args.steps)
        if args.save_weights:
            agent.save(args.save_weights)
            print(f"  weights saved -> {args.save_weights}", flush=True)
    train_s = time.time() - t0

    out = {'algo': 'dqn', 'seed': args.seed, 'window': 1,
           'train_seconds': round(train_s, 1), 'deltas': {}}
    for delta in DELTAS:
        envs = {c: TradingEnv(clean[c], feats[c], bp=0.0005, discrete=True)
                for c in clean.columns}
        rew, sw = evaluate_deadband(agent, envs, w['train_end_idx'] + 1,
                                    w['test_end_idx'], delta)
        port = vol_target_scale(equal_weight_portfolio(rew), target_ann_vol=1.0)
        m = metrics(port)
        out['deltas'][str(delta)] = {'switches': sw,
                                     **{k: float(v) for k, v in m.items()}}
        print(f"  delta={delta:<7} Sharpe={m['Sharpe']:.3f} switches={sw}", flush=True)

    out_dir = BASE / 'runs' / 'v11_validate'
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'v1_deadband_seed{args.seed}_w1.json'
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"  saved -> {path}", flush=True)


if __name__ == '__main__':
    main()