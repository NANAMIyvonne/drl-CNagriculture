"""
V1 Experiment B: Turnover penalty reward shaping.
R'_t = R_t - lambda * |a_t - a_{t-1}|  (in action-index space {0,1,2})

Trains DQN with explicit switching penalty. Baseline code untouched.
"""

import sys
import time
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from data_adapter import adapt
from features import compute_all_features
from env import TradingEnv
from agents.dqn import DQNAgent, DQNConfig
from train import get_windows, set_seed
from evaluate import metrics, equal_weight_portfolio, vol_target_scale


def train_dqn_turnover_penalty(envs, train_end_idx, cfg, total_steps=100000,
                               turnover_lambda=0.003, log_every=10000):
    """DQN training with extra turnover penalty in reward."""
    agent = DQNAgent(cfg)
    names = list(envs.keys())
    n_envs = len(names)
    states = {n: e.reset() for n, e in envs.items()}
    prev_actions = {n: 1 for n in names}  # start flat
    pending = {n: None for n in names}
    t0 = time.time()
    step = 0
    contract_idx = 0
    recent_rewards = []
    recent_penalties = []

    while step < total_steps:
        name = names[contract_idx % n_envs]
        env = envs[name]
        state = states[name]

        if env.t > train_end_idx:
            if pending[name] is not None:
                ps, pa, ppen = pending[name]
                agent.store(ps, pa, 0.0 - ppen, state, True)
                agent.train_step()
                step += 1
                pending[name] = None
            states[name] = env.reset()
            prev_actions[name] = 1
            contract_idx += 1
            continue

        action = agent.select_action(state, training=True)
        next_state, reward, done, _ = env.step(action)

        # turnover penalty: |action - prev_action| in {0,1,2} space
        penalty = turnover_lambda * abs(action - prev_actions[name])

        if pending[name] is not None:
            ps, pa, ppen = pending[name]
            shaped_reward = reward - ppen
            agent.store(ps, pa, shaped_reward, state, done)
            agent.train_step()
            recent_rewards.append(reward)
            recent_penalties.append(ppen)
            step += 1

        pending[name] = (state, action, penalty)
        prev_actions[name] = action

        if done or env.t > train_end_idx:
            agent.store(state, action, 0.0 - penalty, next_state, True)
            agent.train_step()
            step += 1
            pending[name] = None
            states[name] = env.reset()
            prev_actions[name] = 1
        else:
            states[name] = next_state
        contract_idx += 1

        if step > 0 and step % log_every == 0:
            avg_r = np.mean(recent_rewards[-log_every:]) if recent_rewards else 0
            avg_p = np.mean(recent_penalties[-log_every:]) if recent_penalties else 0
            elapsed = time.time() - t0
            print(f"  step {step:6d}/{total_steps} | avg_r={avg_r:.5f} | "
                  f"avg_penalty={avg_p:.5f} | eps={agent.epsilon:.3f} | {elapsed:.0f}s")

    return agent


def evaluate_agent(agent, envs, test_start, test_end):
    agent.online.eval()
    rewards = {}
    for name, env in envs.items():
        state = env.reset()
        while env.t < test_start and env.t < len(env.close) - 1:
            state, _, done, _ = env.step(1)
            if done: break
        ep_r, ep_d = [], []
        while env.t <= test_end and env.t < len(env.close) - 1:
            a = agent.select_action(state, training=False)
            state, r, done, _ = env.step(a)
            ep_r.append(r)
            ep_d.append(env.dates[env.t - 1])
            if done: break
        rewards[name] = pd.Series(ep_r, index=ep_d)
    agent.online.train()
    return rewards


def run_experiment(seed, turnover_lambda, total_steps=100000, train_bp=0.0005):
    set_seed(seed)
    base = Path(__file__).parent.parent
    clean, _ = adapt(base / 'data' / 'rowdata8.xls')
    feats = compute_all_features(clean)
    windows = get_windows(clean.index)

    tag = f"v1_lam{turnover_lambda}_bp{train_bp*10000:.0f}_seed{seed}"
    out_dir = base / 'runs' / 'v1_turnover' / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"V1-B | lambda={turnover_lambda} | seed={seed} | train_bp={train_bp*10000:.0f}bp")
    print(f"{'='*60}")

    cfg = DQNConfig(n_features=9)
    results = {}

    for wi, w in enumerate(windows):
        print(f"--- Window {wi+1} ---")
        envs = {col: TradingEnv(clean[col], feats[col], bp=train_bp, discrete=True)
                for col in clean.columns}
        agent = train_dqn_turnover_penalty(envs, w['train_end_idx'], cfg,
                                           total_steps, turnover_lambda)
        agent.save(str(out_dir / f'dqn_window{wi+1}.pt'))

        # Evaluate at multiple costs
        for eval_bp in [0.0, 0.0005, 0.001, 0.002]:
            eval_envs = {col: TradingEnv(clean[col], feats[col], bp=eval_bp, discrete=True)
                         for col in clean.columns}
            rews = evaluate_agent(agent, eval_envs, w['train_end_idx']+1, w['test_end_idx'])
            port = equal_weight_portfolio(rews)
            ps = vol_target_scale(port, target_ann_vol=1.0)
            m = metrics(ps)
            key = f'window{wi+1}_bp{eval_bp*10000:.0f}'
            results[key] = m['Sharpe']
            if eval_bp == 0.0005:
                print(f"  W{wi+1} @5bp: Sharpe={m['Sharpe']:.3f}")

    with open(out_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--lambda', dest='lam', type=float, default=0.003)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--train-bp', type=float, default=0.0005)
    args = parser.parse_args()
    run_experiment(args.seed, args.lam, args.steps, args.train_bp)