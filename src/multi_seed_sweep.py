"""Multi-seed cost sweep + statistical aggregation. Run after all seeds complete."""

import sys
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from data_adapter import adapt
from features import compute_all_features
from env import TradingEnv
from agents.dqn import DQNAgent, DQNConfig
from agents.a2c import A2CAgent, A2CConfig
from train import get_windows, evaluate_agent
from train_pg_a2c import evaluate_continuous
from baselines import run_baselines
from evaluate import metrics, equal_weight_portfolio, vol_target_scale


def dqn_cost_sweep(base, clean, feats, windows, seeds, bp_list):
    """Run DQN cost sweep for all seeds, both windows."""
    results = {}
    cfg = DQNConfig(n_features=9)
    for seed in seeds:
        model_dir = base / f'dqn_seed{seed}'
        for wi, w in enumerate(windows):
            model_path = model_dir / f'dqn_window{wi+1}.pt'
            if not model_path.exists():
                continue
            agent = DQNAgent(cfg)
            agent.load(str(model_path))
            for bp in bp_list:
                envs = {col: TradingEnv(clean[col], feats[col], bp=bp, discrete=True)
                        for col in clean.columns}
                tr = evaluate_agent(agent, envs, w['train_end_idx']+1, w['test_end_idx'])
                port = equal_weight_portfolio(tr)
                ps = vol_target_scale(port, target_ann_vol=1.0)
                m = metrics(ps)
                key = (seed, wi+1, bp)
                results[key] = m['Sharpe']
    return results


def a2c_cost_sweep(base, clean, feats, windows, seeds, bp_list):
    """Run A2C cost sweep for all seeds, both windows."""
    results = {}
    cfg = A2CConfig(n_features=9)
    for seed in seeds:
        model_dir = base / f'a2c_seed{seed}'
        for wi, w in enumerate(windows):
            model_path = model_dir / f'a2c_window{wi+1}.pt'
            if not model_path.exists():
                continue
            agent = A2CAgent(cfg)
            agent.load(str(model_path))
            for bp in bp_list:
                envs = {col: TradingEnv(clean[col], feats[col], bp=bp, discrete=False)
                        for col in clean.columns}
                tr = evaluate_continuous(agent, envs, w['train_end_idx']+1, w['test_end_idx'])
                port = equal_weight_portfolio(tr)
                ps = vol_target_scale(port, target_ann_vol=1.0)
                m = metrics(ps)
                key = (seed, wi+1, bp)
                results[key] = m['Sharpe']
    return results


def baseline_cost_sweep(clean, windows, bp_list):
    """Baselines cost sweep on each window's test period."""
    results = {}
    for wi, w in enumerate(windows):
        ts, te = w['train_end_idx']+1, w['test_end_idx']
        for bp in bp_list:
            for strat in ['long_only', 'sign_mom', 'macd']:
                all_r = {}
                for col in clean.columns:
                    rewards = run_baselines(clean[col], bp=bp)
                    all_r[col] = rewards[strat].iloc[ts:te+1]
                port = equal_weight_portfolio(all_r)
                ps = vol_target_scale(port, target_ann_vol=1.0)
                m = metrics(ps)
                results[(strat, wi+1, bp)] = m['Sharpe']
    return results


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    torch.set_num_threads(4)
    base = Path(__file__).parent.parent / 'runs'
    data_path = Path(__file__).parent.parent / 'data' / 'rowdata8.xls'

    clean, _ = adapt(data_path)
    feats = compute_all_features(clean)
    windows = get_windows(clean.index)
    seeds = [0, 1, 2]
    bp_list = [0.0, 0.0001, 0.0005, 0.001, 0.002]

    print("Computing DQN cost sweeps (3 seeds × 2 windows × 5 costs)...")
    dqn_r = dqn_cost_sweep(base, clean, feats, windows, seeds, bp_list)
    print("Computing A2C cost sweeps...")
    a2c_r = a2c_cost_sweep(base, clean, feats, windows, seeds, bp_list)
    print("Computing baseline cost sweeps...")
    bl_r = baseline_cost_sweep(clean, windows, bp_list)

    # aggregate
    print("\n" + "="*70)
    print("MULTI-SEED RESULTS (mean ± std across seeds 0,1,2)")
    print("="*70)

    for wi in [1, 2]:
        w = windows[wi-1]
        print(f"\n--- Window {wi} Test: {w['test_start'].date()} ~ {w['test_end'].date()} ---")
        print(f"{'bp':>6s} | {'DQN':>14s} | {'A2C':>14s} | {'Long':>8s} | {'Sign':>8s} | {'MACD':>8s}")
        print("-"*70)
        for bp in bp_list:
            dqn_vals = [dqn_r[(s, wi, bp)] for s in seeds if (s, wi, bp) in dqn_r]
            a2c_vals = [a2c_r[(s, wi, bp)] for s in seeds if (s, wi, bp) in a2c_r]
            dqn_str = f"{np.mean(dqn_vals):+.3f}±{np.std(dqn_vals):.3f}" if dqn_vals else "N/A"
            a2c_str = f"{np.mean(a2c_vals):+.3f}±{np.std(a2c_vals):.3f}" if a2c_vals else "N/A"
            lo = bl_r.get(('long_only', wi, bp), float('nan'))
            sg = bl_r.get(('sign_mom', wi, bp), float('nan'))
            mc = bl_r.get(('macd', wi, bp), float('nan'))
            print(f"{bp*10000:6.1f} | {dqn_str:>14s} | {a2c_str:>14s} | {lo:+8.3f} | {sg:+8.3f} | {mc:+8.3f}")

    # save raw results
    out = {'dqn': {f's{s}_w{w}_bp{bp}': v for (s,w,bp),v in dqn_r.items()},
           'a2c': {f's{s}_w{w}_bp{bp}': v for (s,w,bp),v in a2c_r.items()},
           'baselines': {f'{st}_w{w}_bp{bp}': v for (st,w,bp),v in bl_r.items()}}
    out_path = base / 'multi_seed_results.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(f"\nRaw results saved: {out_path}")


if __name__ == '__main__':
    main()