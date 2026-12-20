"""
Training loop: expanding-window protocol, per-asset-class shared model, multi-seed.

Paper protocol (§4.1/4.3):
  - Initial train on first 6 years → freeze → test next 5 years
  - Retrain on all data up to end of first test → freeze → test remaining
  - One model per asset class (all contracts in class share weights)
  - Transitions from all contracts pooled into one replay buffer

Adapted to our data (2007-10-29 ~ 2026-12-18, ~19 years):
  Window 1: train 2009-03-30 ~ 2015-03-30 (6y) → test 2015-03-30 ~ 2020-03-30 (5y)
  Window 2: train 2009-03-30 ~ 2020-03-30 (11y) → test 2020-03-30 ~ 2026-12-18 (6.7y)
"""

import sys
import json
import time
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from dataclasses import asdict

sys.path.insert(0, str(Path(__file__).parent))
from data_adapter import adapt
from features import compute_features, compute_all_features
from env import TradingEnv
from agents.dqn import DQNAgent, DQNConfig
from evaluate import metrics, equal_weight_portfolio, vol_target_scale


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_windows(dates: pd.DatetimeIndex, initial_train_years: int = 6,
                test_years: int = 5) -> list[dict]:
    """
    Expanding window splits. Returns list of {train_start, train_end, test_start, test_end}.
    Uses actual trading dates (not calendar years) for precision.
    """
    start = dates[0]
    end = dates[-1]
    total_days = len(dates)
    days_per_year = total_days / ((end - start).days / 365.25)

    train_days = int(initial_train_years * days_per_year)
    test_days = int(test_years * days_per_year)

    windows = []
    train_end_idx = min(train_days, total_days - 1)
    test_end_idx = min(train_end_idx + test_days, total_days - 1)

    windows.append({
        'train_start': dates[0],
        'train_end': dates[train_end_idx],
        'test_start': dates[train_end_idx + 1] if train_end_idx + 1 < total_days else dates[train_end_idx],
        'test_end': dates[test_end_idx],
        'train_end_idx': train_end_idx,
        'test_end_idx': test_end_idx,
    })

    # second window: retrain through end of first test
    if test_end_idx + 1 < total_days:
        train_end_idx2 = test_end_idx
        test_end_idx2 = total_days - 1
        windows.append({
            'train_start': dates[0],
            'train_end': dates[train_end_idx2],
            'test_start': dates[train_end_idx2 + 1],
            'test_end': dates[test_end_idx2],
            'train_end_idx': train_end_idx2,
            'test_end_idx': test_end_idx2,
        })

    return windows


def train_dqn_window(envs: dict[str, TradingEnv], train_end_idx: int,
                     cfg: DQNConfig, total_steps: int = 100000,
                     log_every: int = 5000) -> DQNAgent:
    """
    Train one DQN agent on pooled transitions from all contracts.

    CRITICAL: env.step(a_t) returns reward for a_{t-1} (yesterday's position
    earns today's return). We must delay storage by one step so that
    (s_{t-1}, a_{t-1}, R_t, s_t) is the correct transition.
    """
    agent = DQNAgent(cfg)
    contract_names = list(envs.keys())
    n_contracts = len(contract_names)

    states = {}
    # pending transition buffer: (state, action) waiting for its reward
    pending = {}
    for name, env in envs.items():
        states[name] = env.reset()
        pending[name] = None

    step = 0
    contract_idx = 0
    episode_rewards = {name: 0.0 for name in contract_names}
    recent_rewards = []
    t0 = time.time()

    while step < total_steps:
        name = contract_names[contract_idx % n_contracts]
        env = envs[name]
        state = states[name]

        if env.t > train_end_idx:
            # flush pending transition with zero reward (episode boundary)
            if pending[name] is not None:
                ps, pa = pending[name]
                agent.store(ps, pa, 0.0, state, True)
                pending[name] = None
            states[name] = env.reset()
            episode_rewards[name] = 0.0
            contract_idx += 1
            continue

        action = agent.select_action(state, training=True)
        next_state, reward, done, info = env.step(action)

        # reward belongs to the PREVIOUS (state, action) pair
        if pending[name] is not None:
            ps, pa = pending[name]
            agent.store(ps, pa, reward, state, done)
            loss = agent.train_step()
            step += 1

        # current (state, action) becomes pending for next reward
        pending[name] = (state, action)
        episode_rewards[name] += reward

        if done or env.t > train_end_idx:
            # flush: last action gets zero future reward (terminal)
            agent.store(state, action, 0.0, next_state, True)
            loss = agent.train_step()
            step += 1
            pending[name] = None
            recent_rewards.append(episode_rewards[name])
            episode_rewards[name] = 0.0
            states[name] = env.reset()
        else:
            states[name] = next_state

        contract_idx += 1

        if step % log_every == 0 and step > 0:
            avg_r = np.mean(recent_rewards[-20:]) if recent_rewards else 0.0
            avg_loss = np.mean(agent.losses[-log_every:]) if agent.losses else 0.0
            elapsed = time.time() - t0
            print(f"  step {step:6d}/{total_steps} | ε={agent.epsilon:.3f} | "
                  f"loss={avg_loss:.4f} | avg_ep_reward={avg_r:.1f} | "
                  f"{elapsed:.0f}s")

    return agent


def evaluate_agent(agent: DQNAgent, envs: dict[str, TradingEnv],
                   test_start_idx: int, test_end_idx: int,
                   bp: float = 0.0020) -> dict[str, pd.Series]:
    """
    Freeze agent, run greedily on test period. Return per-contract reward series.
    Re-creates envs with test bp to evaluate at different cost levels.
    """
    agent.online.eval()
    rewards = {}

    for name, env in envs.items():
        state = env.reset()
        # fast-forward to test start (no agent needed, rewards discarded)
        while env.t < test_start_idx and env.t < len(env.close) - 1:
            state, _, done, _ = env.step(1)  # flat action, just advance time
            if done:
                break

        ep_rewards = []
        ep_dates = []
        while env.t <= test_end_idx and env.t < len(env.close) - 1:
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)
            ep_rewards.append(reward)
            ep_dates.append(env.dates[env.t - 1])
            if done:
                break

        rewards[name] = pd.Series(ep_rewards, index=ep_dates, name=name)

    agent.online.train()
    return rewards


def run_experiment(seed: int = 0, total_steps: int = 100000,
                   data_path: str = None, out_dir: str = None):
    """Full experiment: one seed, expanding windows, train + evaluate."""
    set_seed(seed)

    base = Path(__file__).parent.parent
    data_path = data_path or str(base / 'data' / 'rowdata8.xls')
    out_dir = Path(out_dir) if out_dir else base / 'runs' / f'dqn_seed{seed}'
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== DQN Experiment | seed={seed} | steps={total_steps} ===\n")

    # data
    clean, report = adapt(data_path)
    all_feats = compute_all_features(clean)

    # windows
    dates = clean.index
    windows = get_windows(dates)
    print(f"Data: {dates[0].date()} ~ {dates[-1].date()}, {len(dates)} days")
    for i, w in enumerate(windows):
        print(f"  Window {i+1}: train {w['train_start'].date()}~{w['train_end'].date()} "
              f"→ test {w['test_start'].date()}~{w['test_end'].date()}")
    print()

    cfg = DQNConfig(n_features=9, device='cpu')
    all_results = {}

    for wi, w in enumerate(windows):
        print(f"--- Window {wi+1} ---")

        # create envs (full history, training loop respects window boundary)
        envs = {}
        for col in clean.columns:
            envs[col] = TradingEnv(clean[col], all_feats[col],
                                   bp=cfg.gamma * 0 + 0.0020, discrete=True)

        # train
        agent = train_dqn_window(envs, w['train_end_idx'], cfg, total_steps)
        agent.save(str(out_dir / f'dqn_window{wi+1}.pt'))

        # evaluate on test period
        test_rewards = evaluate_agent(agent, envs,
                                      w['train_end_idx'] + 1, w['test_end_idx'])

        # metrics
        port = equal_weight_portfolio(test_rewards)
        port_scaled = vol_target_scale(port, target_ann_vol=1.0)
        m = metrics(port_scaled)
        all_results[f'window{wi+1}'] = m

        print(f"\n  Test portfolio (vol-scaled):")
        print(f"    Sharpe={m['Sharpe']:.3f}  E(R)={m['E(R)']:.3f}  "
              f"Std={m['Std']:.3f}  MDD={m['MDD']:.3f}")

        # per-contract
        print(f"  Per-contract Sharpe:")
        for name, r in test_rewards.items():
            cm = metrics(r)
            print(f"    {name}: {cm['Sharpe']:.3f}")
        print()

    # save results
    results_path = out_dir / 'results.json'
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    print(f"Results saved: {results_path}")
    return all_results


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    # quick smoke test: 5000 steps, seed 0
    run_experiment(seed=0, total_steps=5000)
