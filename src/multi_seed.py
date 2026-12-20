"""Multi-seed experiments for statistical robustness (paper uses 10 seeds)."""

import sys
import json
import time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def run_multi_seed_dqn(seeds=(0, 1, 2), total_steps=100000):
    from train import run_experiment
    results = {}
    for seed in seeds:
        print(f"\n{'='*60}")
        print(f"DQN seed={seed}")
        print(f"{'='*60}")
        r = run_experiment(seed=seed, total_steps=total_steps)
        results[f'seed{seed}'] = r
    return results


def run_multi_seed_a2c(seeds=(0, 1, 2), total_steps=100000):
    from train_pg_a2c import run_a2c_experiment
    results = {}
    for seed in seeds:
        print(f"\n{'='*60}")
        print(f"A2C seed={seed}")
        print(f"{'='*60}")
        r = run_a2c_experiment(seed=seed, total_steps=total_steps)
        results[f'seed{seed}'] = r
    return results


def run_multi_seed_pg(seeds=(0, 1, 2), total_episodes=200):
    from train_pg_a2c import run_pg_experiment
    results = {}
    for seed in seeds:
        print(f"\n{'='*60}")
        print(f"PG seed={seed}")
        print(f"{'='*60}")
        r = run_pg_experiment(seed=seed, total_episodes=total_episodes)
        results[f'seed{seed}'] = r
    return results


def aggregate_results(base_dir: Path, algo: str, seeds=(0, 1, 2)):
    """Load per-seed results and compute mean/std of Sharpe."""
    sharpes = {'window1': [], 'window2': []}
    for seed in seeds:
        p = base_dir / f'{algo}_seed{seed}' / 'results.json'
        if p.exists():
            with open(p, encoding='utf-8') as f:
                r = json.load(f)
            for w in ['window1', 'window2']:
                if w in r:
                    sharpes[w].append(r[w]['Sharpe'])

    print(f"\n=== {algo.upper()} Multi-Seed Summary ===")
    for w, vals in sharpes.items():
        if vals:
            print(f"  {w}: Sharpe = {np.mean(vals):.3f} ± {np.std(vals):.3f} "
                  f"(n={len(vals)}, values={[f'{v:.3f}' for v in vals]})")


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--algo', choices=['dqn', 'a2c', 'pg', 'all'], default='all')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()

    base = Path(__file__).parent.parent / 'runs'

    if args.summary_only:
        for algo in ['dqn', 'a2c', 'pg']:
            aggregate_results(base, algo, args.seeds)
    else:
        if args.algo in ('dqn', 'all'):
            run_multi_seed_dqn(args.seeds, args.steps)
        if args.algo in ('a2c', 'all'):
            run_multi_seed_a2c(args.seeds, args.steps)
        if args.algo in ('pg', 'all'):
            run_multi_seed_pg(args.seeds, args.episodes)
        print("\n\n")
        for algo in ['dqn', 'a2c', 'pg']:
            aggregate_results(base, algo, args.seeds)