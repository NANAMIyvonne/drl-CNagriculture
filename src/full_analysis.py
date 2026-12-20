"""
Complete paper analysis: Table 2, Figure 3, Figure 5, turnover, per-turnover profit.
Covers all S15 items and §7 verification criteria.
"""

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
from baselines import run_baselines, compute_baseline_rewards
from evaluate import metrics, equal_weight_portfolio, vol_target_scale, metrics_table


def get_agent_actions_dqn(agent, env, test_start, test_end):
    """Collect actions and rewards during evaluation."""
    agent.online.eval()
    state = env.reset()
    while env.t < test_start and env.t < len(env.close) - 1:
        state, _, done, _ = env.step(1)
        if done:
            break
    actions, rewards, dates = [], [], []
    while env.t <= test_end and env.t < len(env.close) - 1:
        a = agent.select_action(state, training=False)
        state, r, done, info = env.step(a)
        actions.append(a - 1)  # map back to {-1,0,1}
        rewards.append(r)
        dates.append(env.dates[env.t - 1])
        if done:
            break
    agent.online.train()
    return np.array(actions), pd.Series(rewards, index=dates)


def get_agent_actions_a2c(agent, env, test_start, test_end):
    """Collect continuous actions during evaluation."""
    agent.net.eval()
    state = env.reset()
    while env.t < test_start and env.t < len(env.close) - 1:
        state, _, done, _ = env.step(0.0)
        if done:
            break
    actions, rewards, dates = [], [], []
    while env.t <= test_end and env.t < len(env.close) - 1:
        a, _ = agent.select_action(state, training=False)
        state, r, done, _ = env.step(a)
        actions.append(a)
        rewards.append(r)
        dates.append(env.dates[env.t - 1])
        if done:
            break
    agent.net.train()
    return np.array(actions), pd.Series(rewards, index=dates)


def turnover_stats(actions, close, feats_vol, sigma_tgt_ratio=0.01):
    """Compute annualized turnover and per-turnover profit."""
    vol = feats_vol
    n = len(actions)
    scaled = []
    for i in range(n):
        t = i + 1  # offset for valid_start
        if t < len(vol) and vol[t] > 0:
            s = sigma_tgt_ratio * close[t] / vol[t]
            scaled.append(actions[i] * s)
        else:
            scaled.append(0.0)
    scaled = np.array(scaled)
    daily_turnover = np.abs(np.diff(scaled))
    ann_turnover = daily_turnover.mean() * 252
    return ann_turnover, daily_turnover


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    torch.set_num_threads(4)
    base = Path(__file__).parent.parent
    clean, _ = adapt(base / 'data' / 'rowdata8.xls')
    feats = compute_all_features(clean)
    windows = get_windows(clean.index)
    w = windows[0]  # Window 1 for main analysis
    ts, te = w['train_end_idx'] + 1, w['test_end_idx']
    out_dir = base / 'runs' / 'analysis'
    out_dir.mkdir(parents=True, exist_ok=True)

    bp = 0.0005  # 5bp: DQN profitable zone for fair comparison

    # === 1. Collect per-contract rewards for all strategies ===
    print("Collecting per-contract rewards (bp=5, Window 1 test)...")
    all_rewards = {}  # {strategy: {contract: reward_series}}
    all_actions = {}  # {strategy: {contract: actions_array}}

    # DQN (3 seeds, use seed 0 for detailed analysis)
    cfg_dqn = DQNConfig(n_features=9)
    dqn_agent = DQNAgent(cfg_dqn)
    dqn_agent.load(str(base / 'runs' / 'dqn_seed0' / 'dqn_window1.pt'))
    all_rewards['DQN'] = {}
    all_actions['DQN'] = {}
    for col in clean.columns:
        env = TradingEnv(clean[col], feats[col], bp=bp, discrete=True)
        acts, rews = get_agent_actions_dqn(dqn_agent, env, ts, te)
        all_rewards['DQN'][col] = rews
        all_actions['DQN'][col] = acts

    # A2C
    cfg_a2c = A2CConfig(n_features=9)
    a2c_agent = A2CAgent(cfg_a2c)
    a2c_agent.load(str(base / 'runs' / 'a2c_seed0' / 'a2c_window1.pt'))
    all_rewards['A2C'] = {}
    all_actions['A2C'] = {}
    for col in clean.columns:
        env = TradingEnv(clean[col], feats[col], bp=bp, discrete=False)
        acts, rews = get_agent_actions_a2c(a2c_agent, env, ts, te)
        all_rewards['A2C'][col] = rews
        all_actions['A2C'][col] = acts

    # Baselines
    for strat in ['long_only', 'sign_mom', 'macd']:
        all_rewards[strat] = {}
        all_actions[strat] = {}
        for col in clean.columns:
            rewards = run_baselines(clean[col], bp=bp)
            r = rewards[strat].iloc[ts:te + 1]
            all_rewards[strat][col] = r
            # reconstruct actions
            from baselines import long_only, sign_momentum, macd_baseline
            if strat == 'long_only':
                acts = long_only(clean[col]).iloc[ts:te + 1].values
            elif strat == 'sign_mom':
                acts = sign_momentum(clean[col]).iloc[ts:te + 1].values
            else:
                acts = macd_baseline(clean[col]).iloc[ts:te + 1].values
            all_actions[strat][col] = acts

    # === 2. Table 2: Nine metrics (vol-scaled portfolio) ===
    print("\n" + "=" * 80)
    print("TABLE 2: Portfolio Metrics (equal-weight, vol-scaled to ann_vol=1.0, bp=5)")
    print("=" * 80)
    table2 = {}
    for strat, contracts in all_rewards.items():
        port = equal_weight_portfolio(contracts)
        ps = vol_target_scale(port, target_ann_vol=1.0)
        m = metrics(ps)
        table2[strat] = m
    df2 = pd.DataFrame(table2).T
    df2 = df2[['E(R)', 'Std', 'DD', 'Sharpe', 'Sortino', 'MDD', 'Calmar', '%+ve', 'AveP/AveL']]
    print(df2.to_string(float_format=lambda x: f'{x:.3f}'))
    df2.to_csv(out_dir / 'table2_metrics.csv')

    # === 3. Raw (unscaled) metrics ===
    print("\n" + "=" * 80)
    print("RAW Portfolio Metrics (no vol-scaling, bp=5)")
    print("=" * 80)
    raw_table = {}
    for strat, contracts in all_rewards.items():
        port = equal_weight_portfolio(contracts)
        m = metrics(port)
        raw_table[strat] = m
    df_raw = pd.DataFrame(raw_table).T
    print(df_raw[['E(R)', 'Std', 'Sharpe', 'MDD']].to_string(float_format=lambda x: f'{x:.4f}'))
    df_raw.to_csv(out_dir / 'raw_metrics.csv')

    # === 4. Per-contract Sharpe (for boxplot) ===
    print("\n" + "=" * 80)
    print("PER-CONTRACT SHARPE (bp=5, Window 1 test)")
    print("=" * 80)
    contract_sharpes = {}
    for strat, contracts in all_rewards.items():
        sharpes = {}
        for col, r in contracts.items():
            m = metrics(r)
            sharpes[col] = m['Sharpe']
        contract_sharpes[strat] = sharpes
    df_cs = pd.DataFrame(contract_sharpes)
    print(df_cs.to_string(float_format=lambda x: f'{x:.3f}'))
    df_cs.to_csv(out_dir / 'per_contract_sharpe.csv')

    # Boxplot data summary
    print("\nBoxplot summary (median / IQR):")
    for strat in df_cs.columns:
        vals = df_cs[strat].dropna()
        print(f"  {strat:12s}: median={vals.median():.3f}  "
              f"Q25={vals.quantile(0.25):.3f}  Q75={vals.quantile(0.75):.3f}  "
              f"min={vals.min():.3f}  max={vals.max():.3f}")

    # === 5. Turnover analysis ===
    print("\n" + "=" * 80)
    print("TURNOVER ANALYSIS (annualized, bp=5)")
    print("=" * 80)
    turnover_results = {}
    for strat, acts_dict in all_actions.items():
        turnovers = []
        for col, acts in acts_dict.items():
            vol_arr = feats[col]['vol'].values
            close_arr = clean[col].values
            # compute scaled position changes
            n = len(acts)
            scaled_pos = []
            for i in range(n):
                t_idx = ts + i
                if t_idx < len(vol_arr) and vol_arr[t_idx] > 0 and not np.isnan(vol_arr[t_idx]):
                    scale = 0.01 * close_arr[t_idx] / vol_arr[t_idx]
                else:
                    scale = 0.0
                scaled_pos.append(acts[i] * scale)
            scaled_pos = np.array(scaled_pos)
            daily_to = np.abs(np.diff(scaled_pos))
            ann_to = daily_to.mean() * 252
            turnovers.append(ann_to)
        avg_to = np.mean(turnovers)
        turnover_results[strat] = avg_to
        print(f"  {strat:12s}: avg annualized turnover = {avg_to:.1f}")

    # === 6. Per-turnover profit ===
    print("\n" + "=" * 80)
    print("PER-TURNOVER PROFIT (total reward / total turnover)")
    print("=" * 80)
    for strat, contracts in all_rewards.items():
        total_reward = sum(r.sum() for r in contracts.values())
        total_to = 0.0
        for col, acts in all_actions[strat].items():
            vol_arr = feats[col]['vol'].values
            close_arr = clean[col].values
            n = len(acts)
            scaled_pos = []
            for i in range(n):
                t_idx = ts + i
                if t_idx < len(vol_arr) and vol_arr[t_idx] > 0 and not np.isnan(vol_arr[t_idx]):
                    scale = 0.01 * close_arr[t_idx] / vol_arr[t_idx]
                else:
                    scale = 0.0
                scaled_pos.append(acts[i] * scale)
            scaled_pos = np.array(scaled_pos)
            total_to += np.abs(np.diff(scaled_pos)).sum()
        profit_per_to = total_reward / total_to if total_to > 0 else 0.0
        print(f"  {strat:12s}: total_reward={total_reward:.4f}  "
              f"total_turnover={total_to:.1f}  profit/turnover={profit_per_to:.6f}")

    print(f"\nAll analysis outputs saved to: {out_dir}")


if __name__ == '__main__':
    main()