"""Training loops for PG and A2C, same expanding-window protocol as DQN."""

import sys
import time
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from data_adapter import adapt
from features import compute_all_features
from env import TradingEnv
from agents.pg import PGAgent, PGConfig
from agents.a2c import A2CAgent, A2CConfig
from evaluate import metrics, equal_weight_portfolio, vol_target_scale
from train import get_windows, set_seed


def train_pg_window(envs: dict[str, TradingEnv], train_end_idx: int,
                    cfg: PGConfig, total_episodes: int = 2000,
                    log_every: int = 200, agent: PGAgent = None,
                    start_episode: int = 0) -> PGAgent:
    """
    PG training: one episode = one contract traversal within training window.
    Reward alignment: env.step(a_t) returns R_t for a_{t-1}.
    We delay reward storage so log_prob(a_t) is paired with R_{t+1}.
    Resume: pass a trained agent + start_episode (RNG state restored by caller).
    """
    agent = agent if agent is not None else PGAgent(cfg)
    names = list(envs.keys())
    t0 = time.time()
    ep_rewards_log = []

    for ep in range(start_episode, total_episodes):
        name = names[ep % len(names)]
        env = envs[name]
        state = env.reset()
        ep_reward = 0.0
        step_in_ep = 0

        while env.t <= train_end_idx:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)

            # reward is for PREVIOUS action; skip r0 (initial flat, always 0)
            if step_in_ep > 0:
                agent.store_reward(reward)
            step_in_ep += 1
            ep_reward += reward
            state = next_state
            if done:
                break

        # last action's reward is unobserved (beyond window); drop its log_prob
        # instead of fabricating a zero reward, keeping log_probs/rewards aligned.
        if agent.log_probs:
            agent.log_probs.pop()
        loss = agent.finish_episode()
        ep_rewards_log.append(ep_reward)

        if (ep + 1) % log_every == 0:
            avg_r = np.mean(ep_rewards_log[-log_every:])
            elapsed = time.time() - t0
            print(f"  ep {ep+1:5d}/{total_episodes} | loss={loss:.3f} | "
                  f"avg_ep_reward={avg_r:.1f} | {elapsed:.0f}s")

    return agent


def train_a2c_window(envs: dict[str, TradingEnv], train_end_idx: int,
                     cfg: A2CConfig, total_steps: int = 100000,
                     log_every: int = 5000) -> A2CAgent:
    """
    A2C training: synchronous parallel envs (all contracts).
    Reward alignment: env.step(a_t) returns R_t for a_{t-1}.
    Delay storage so (s_{t-1}, a_{t-1}, R_t, s_t) is correct.
    """
    agent = A2CAgent(cfg)
    names = list(envs.keys())
    n_envs = len(names)
    states = {n: e.reset() for n, e in envs.items()}
    pending = {n: None for n in names}
    t0 = time.time()

    batch_states = []
    batch_actions = []
    batch_rewards = []
    batch_next_states = []
    batch_dones = []
    recent_rewards = []
    step = 0
    contract_idx = 0

    while step < total_steps:
        name = names[contract_idx % n_envs]
        env = envs[name]
        state = states[name]

        if env.t > train_end_idx:
            # window boundary: discard incomplete pending transition (reward beyond window)
            pending[name] = None
            states[name] = env.reset()
            contract_idx += 1
            continue

        action, info = agent.select_action(state, training=True)
        next_state, reward, done, _ = env.step(action)

        # reward belongs to PREVIOUS (state, action)
        if pending[name] is not None:
            ps, pa = pending[name]
            batch_states.append(ps)
            batch_actions.append(pa)
            batch_rewards.append(reward)
            batch_next_states.append(state)
            batch_dones.append(float(done))
            recent_rewards.append(reward)
            step += 1

        pending[name] = (state, action)

        if done or env.t > train_end_idx:
            # episode ended: discard incomplete pending transition (no fabricated zero)
            pending[name] = None
            states[name] = env.reset()
        else:
            states[name] = next_state
        contract_idx += 1

        # update when batch full
        if len(batch_states) >= cfg.batch_size:
            agent.update(
                np.array(batch_states), np.array(batch_actions),
                np.array(batch_rewards), np.array(batch_next_states),
                np.array(batch_dones)
            )
            batch_states, batch_actions, batch_rewards = [], [], []
            batch_next_states, batch_dones = [], []
            # discard incomplete pending transitions so no sample spans an update
            # (strictly on-policy; fixes stale-sample bias from delayed rewards)
            for n in names:
                pending[n] = None

        if step > 0 and step % log_every == 0:
            avg_r = np.mean(recent_rewards[-log_every:]) if recent_rewards else 0.0
            elapsed = time.time() - t0
            last = agent.losses[-1] if agent.losses else {}
            print(f"  step {step:6d}/{total_steps} | "
                  f"actor_loss={last.get('actor_loss', 0):.4f} | "
                  f"critic_loss={last.get('critic_loss', 0):.4f} | "
                  f"avg_reward={avg_r:.4f} | {elapsed:.0f}s")

    return agent


def evaluate_continuous(agent, envs, test_start_idx, test_end_idx):
    """Evaluate A2C (continuous actions) on test period."""
    agent.net.eval()
    rewards = {}
    for name, env in envs.items():
        state = env.reset()
        while env.t < test_start_idx and env.t < len(env.close) - 1:
            state, _, done, _ = env.step(0.0)
            if done:
                break
        ep_rewards, ep_dates = [], []
        while env.t <= test_end_idx:
            action, _ = agent.select_action(state, training=False)
            state, reward, done, _ = env.step(action)
            ep_rewards.append(reward)
            ep_dates.append(env.dates[env.t - 1])
            if done:
                break
        rewards[name] = pd.Series(ep_rewards, index=ep_dates, name=name)
    agent.net.train()
    return rewards


def evaluate_discrete(agent, envs, test_start_idx, test_end_idx):
    """Evaluate PG (discrete actions) on test period."""
    agent.policy.eval()
    rewards = {}
    for name, env in envs.items():
        state = env.reset()
        while env.t < test_start_idx and env.t < len(env.close) - 1:
            state, _, done, _ = env.step(1)
            if done:
                break
        ep_rewards, ep_dates = [], []
        while env.t <= test_end_idx:
            action = agent.select_action(state)
            # clear trajectory buffer (we don't update during eval)
            agent.log_probs = []
            agent.rewards = []
            state, reward, done, _ = env.step(action)
            ep_rewards.append(reward)
            ep_dates.append(env.dates[env.t - 1])
            if done:
                break
        rewards[name] = pd.Series(ep_rewards, index=ep_dates, name=name)
    agent.policy.train()
    return rewards


def run_pg_experiment(seed=0, total_episodes=2000):
    set_seed(seed)
    base = Path(__file__).parent.parent
    clean, _ = adapt(base / 'data' / 'rowdata8.xls')
    all_feats = compute_all_features(clean)
    windows = get_windows(clean.index)
    out_dir = base / 'runs' / f'pg_seed{seed}'
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== PG Experiment | seed={seed} | episodes={total_episodes} ===\n")
    cfg = PGConfig(n_features=9)
    results = {}

    for wi, w in enumerate(windows):
        print(f"--- Window {wi+1} ---")
        envs = {col: TradingEnv(clean[col], all_feats[col], bp=0.002, discrete=True)
                for col in clean.columns}
        agent = train_pg_window(envs, w['train_end_idx'], cfg, total_episodes)
        agent.save(str(out_dir / f'pg_window{wi+1}.pt'))
        test_rewards = evaluate_discrete(agent, envs, w['train_end_idx']+1, w['test_end_idx'])
        port = equal_weight_portfolio(test_rewards)
        port_scaled = vol_target_scale(port, target_ann_vol=1.0)
        m = metrics(port_scaled)
        results[f'window{wi+1}'] = m
        print(f"  Sharpe={m['Sharpe']:.3f}  E(R)={m['E(R)']:.3f}  MDD={m['MDD']:.3f}\n")

    with open(out_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    return results


def run_a2c_experiment(seed=0, total_steps=100000):
    set_seed(seed)
    base = Path(__file__).parent.parent
    clean, _ = adapt(base / 'data' / 'rowdata8.xls')
    all_feats = compute_all_features(clean)
    windows = get_windows(clean.index)
    out_dir = base / 'runs' / f'a2c_seed{seed}'
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== A2C Experiment | seed={seed} | steps={total_steps} ===\n")
    cfg = A2CConfig(n_features=9)
    results = {}

    for wi, w in enumerate(windows):
        print(f"--- Window {wi+1} ---")
        envs = {col: TradingEnv(clean[col], all_feats[col], bp=0.002, discrete=False)
                for col in clean.columns}
        agent = train_a2c_window(envs, w['train_end_idx'], cfg, total_steps)
        agent.save(str(out_dir / f'a2c_window{wi+1}.pt'))
        test_rewards = evaluate_continuous(agent, envs, w['train_end_idx']+1, w['test_end_idx'])
        port = equal_weight_portfolio(test_rewards)
        port_scaled = vol_target_scale(port, target_ann_vol=1.0)
        m = metrics(port_scaled)
        results[f'window{wi+1}'] = m
        print(f"  Sharpe={m['Sharpe']:.3f}  E(R)={m['E(R)']:.3f}  MDD={m['MDD']:.3f}\n")

    with open(out_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    return results


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--algo', choices=['pg', 'a2c'], default='pg')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=5000)
    args = parser.parse_args()

    if args.algo == 'pg':
        run_pg_experiment(seed=args.seed, total_episodes=args.steps)
    else:
        run_a2c_experiment(seed=args.seed, total_steps=args.steps)
