"""v1.1 single-seed validation: one expanding window (default W1), full budget,
same protocol as baseline.

Isolates the correctness-fix effect (no step-count change vs baseline).
Reports Sharpe @20bp (training cost, comparable to old PG/A2C) and @5bp (DQN headline).
Saves to runs/v11_validate/ (does NOT overwrite baseline runs/).

Usage:
  python -I scripts/validate_v11.py --algo pg  --episodes 2000
  python -I scripts/validate_v11.py --algo dqn --steps 100000 --window 2
  python -I scripts/validate_v11.py --algo a2c --steps 100000
"""
import sys
import json
import time
import argparse
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from data_adapter import adapt
from features import compute_all_features
from env import TradingEnv
from train import get_windows, set_seed, train_dqn_window, evaluate_agent
from train_pg_a2c import (train_pg_window, train_a2c_window,
                          evaluate_discrete, evaluate_continuous)
from agents.dqn import DQNConfig
from agents.pg import PGConfig, PGAgent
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
    ap.add_argument('--window', type=int, choices=[1, 2], default=1)
    ap.add_argument('--steps', type=int, default=100000)
    ap.add_argument('--episodes', type=int, default=2000)
    ap.add_argument('--checkpoint', help='PG: save weights+optimizer+RNG after training')
    ap.add_argument('--resume', help='PG: resume from checkpoint (continues to --episodes)')
    ap.add_argument('--label', help='output filename stem (default: {algo}_seed{seed}_w1)')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    set_seed(args.seed)

    clean, _ = adapt(BASE / 'data' / 'rowdata8.xls')
    feats = compute_all_features(clean)
    w = get_windows(clean.index)[args.window - 1]
    print(f"=== v1.1 validate | {args.algo} seed{args.seed} | W{args.window} "
          f"train~{w['train_end'].date()} test~{w['test_end'].date()} ===", flush=True)

    train_envs = {c: TradingEnv(clean[c], feats[c], bp=0.002,
                                discrete=(args.algo != 'a2c')) for c in clean.columns}
    t0 = time.time()
    if args.algo == 'dqn':
        agent = train_dqn_window(train_envs, w['train_end_idx'], DQNConfig(),
                                 total_steps=args.steps)
    elif args.algo == 'pg':
        start_episode = 0
        pg_agent = None
        if args.resume:
            ck = torch.load(args.resume, map_location='cpu', weights_only=True)
            pg_agent = PGAgent(PGConfig())
            pg_agent.policy.load_state_dict(ck['policy'])
            pg_agent.optimizer.load_state_dict(ck['optimizer'])
            pg_agent.episode_count = ck['episode_count']
            torch.set_rng_state(ck['torch_rng'])
            start_episode = ck['episode_count']
            print(f"  resumed from {args.resume} @ episode {start_episode}", flush=True)
        agent = train_pg_window(train_envs, w['train_end_idx'], PGConfig(),
                                total_episodes=args.episodes,
                                agent=pg_agent, start_episode=start_episode)
        if args.checkpoint:
            torch.save({'policy': agent.policy.state_dict(),
                        'optimizer': agent.optimizer.state_dict(),
                        'episode_count': agent.episode_count,
                        'torch_rng': torch.get_rng_state()}, args.checkpoint)
            print(f"  checkpoint saved -> {args.checkpoint} (ep {agent.episode_count})",
                  flush=True)
    else:
        agent = train_a2c_window(train_envs, w['train_end_idx'], A2CConfig(),
                                 total_steps=args.steps)
    train_s = time.time() - t0

    out = {'algo': args.algo, 'seed': args.seed, 'window': args.window,
           'train_seconds': round(train_s, 1)}
    if args.algo == 'pg':
        out['episodes'] = args.episodes
    for bp, tag in [(0.002, '20bp'), (0.0005, '5bp')]:
        m = eval_at(agent, args.algo, clean, feats, w, bp)
        out[tag] = {k: float(v) for k, v in m.items()}
        print(f"  @{tag}: Sharpe={m['Sharpe']:.3f} E(R)={m['E(R)']:.3f} "
              f"MDD={m['MDD']:.3f}", flush=True)

    out_dir = BASE / 'runs' / 'v11_validate'
    out_dir.mkdir(parents=True, exist_ok=True)
    label = args.label or f'{args.algo}_seed{args.seed}_w{args.window}'
    with open(out_dir / f'{label}.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"  train_time={train_s:.0f}s saved -> runs/v11_validate/{label}.json",
          flush=True)


if __name__ == '__main__':
    main()