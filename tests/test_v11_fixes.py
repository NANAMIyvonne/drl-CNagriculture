"""Regression smoke tests for v1.1 correctness fixes (issue #2).

Cheap, no full training. Verifies:
  #2 PG log_prob/returns shape [T] and non-zero policy gradient
  #3a A2C TanhNormal: action in (-1,1), finite density, gradient flows
  #4 env captures last-day reward (advisor's only-last-day-jump repro),
     terminal next_state stays (60, n_features); train loops hit boundary cleanly
Run: python -I tests/test_v11_fixes.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from env import TradingEnv
from agents.pg import PGAgent, PGConfig
from agents.a2c import A2CAgent, A2CConfig

FAIL = []


def check(name, cond):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        FAIL.append(name)


def synthetic_env(n=100, jump_last=True):
    dates = pd.date_range('2020-01-01', periods=n, freq='B')
    close = np.full(n, 1000.0)
    if jump_last:
        close[-1] = 1010.0  # only price jump on the final day
    close = pd.Series(close, index=dates)
    cols = {f'f{i}': np.zeros(n) for i in range(9)}
    cols['vol'] = np.full(n, 20.0)
    feats = pd.DataFrame(cols, index=dates)
    return TradingEnv(close, feats, bp=0.002, discrete=True, window=60)


def test_env_last_day():
    print("#4 env last-day capture")
    env = synthetic_env(n=100, jump_last=True)
    env.reset()
    last_idx = len(env.close) - 1
    rewards, dates = [], []
    while env.t <= last_idx:
        s, r, done, info = env.step(2)  # hold long
        rewards.append(r)
        dates.append(env.t - 1)
        if done:
            check("terminal next_state shape (60,9)", s.shape == (60, 9))
            break
    check("last trading day evaluated", dates[-1] == last_idx)
    check("last-day reward non-zero (only-last-day jump)", abs(rewards[-1]) > 1e-9)
    # expected: scale=0.5, gross=0.5*10=5, /close[98]=1000 -> 0.005
    check("last-day reward ~0.005", abs(rewards[-1] - 0.005) < 1e-6)

    # flat-only jump test: no position -> reward must be 0 even on jump day
    env2 = synthetic_env(n=100, jump_last=True)
    env2.reset()
    rs = []
    while env2.t <= last_idx:
        s, r, done, _ = env2.step(1)  # flat
        rs.append(r)
        if done:
            break
    check("flat position earns 0 on jump day", abs(rs[-1]) < 1e-12)


def test_pg_gradient():
    print("#2 PG shape + gradient")
    torch.manual_seed(0)
    agent = PGAgent(PGConfig())
    T = 30
    for t in range(T):
        state = np.random.randn(60, 9).astype(np.float32)
        agent.select_action(state)
        agent.store_reward(float(np.random.randn()) * 0.01)
    lp = torch.stack(agent.log_probs).squeeze(-1)
    check("log_probs shape [T]", tuple(lp.shape) == (T,))
    returns = torch.tensor(agent.rewards, dtype=torch.float32)
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)
    check("returns shape [T]", tuple(returns.shape) == (T,))
    loss = -(lp * returns).sum()
    check("product stays [T] (no [T,T] broadcast)", (lp * returns).shape == (T,))
    agent.optimizer.zero_grad()
    loss.backward()
    gnorm = sum(float(p.grad.norm()) for p in agent.policy.parameters()
                if p.grad is not None)
    check(f"policy gradient non-zero (norm={gnorm:.4f})", gnorm > 1e-6)


def test_a2c_tanhnormal():
    print("#3a A2C TanhNormal")
    torch.manual_seed(0)
    agent = A2CAgent(A2CConfig())
    state = np.random.randn(60, 9).astype(np.float32)
    a, info = agent.select_action(state, training=True)
    check("action strictly in (-1,1)", -1.0 < a < 1.0)
    check("log_prob finite", np.isfinite(float(info['log_prob'].item())))
    # eval action = tanh(raw mean), bounded
    a_eval, _ = agent.select_action(state, training=False)
    check("eval action in (-1,1)", -1.0 < a_eval < 1.0)
    # batch update runs and gradient flows
    B = 128
    states = np.random.randn(B, 60, 9).astype(np.float32)
    actions = np.tanh(np.random.randn(B)).astype(np.float32)
    rewards = (np.random.randn(B) * 0.01).astype(np.float32)
    next_states = np.random.randn(B, 60, 9).astype(np.float32)
    dones = np.zeros(B, dtype=np.float32)
    before = agent.net.actor_mean[0].weight.detach().clone()
    info = agent.update(states, actions, rewards, next_states, dones)
    check("update actor_loss finite", np.isfinite(info['actor_loss']))
    delta = float((agent.net.actor_mean[0].weight.detach() - before).norm())
    check(f"actor gradient flows (delta={delta:.2e})", delta > 0)


def test_train_loops_boundary():
    print("#4/#3b train loops hit boundary cleanly (real data)")
    from data_adapter import adapt
    from features import compute_all_features
    from train import train_dqn_window, set_seed
    from train_pg_a2c import train_pg_window, train_a2c_window
    from agents.dqn import DQNConfig
    base = Path(__file__).parent.parent
    clean, _ = adapt(base / 'data' / 'rowdata8.xls')
    feats = compute_all_features(clean)
    set_seed(0)
    # small train_end_idx forces window boundary quickly
    probe = TradingEnv(clean[clean.columns[0]], feats[clean.columns[0]])
    te = probe.valid_start + 40

    envs = {c: TradingEnv(clean[c], feats[c], discrete=True) for c in clean.columns}
    dqn = train_dqn_window(envs, te, DQNConfig(), total_steps=400, log_every=10000)
    check("DQN train loop runs to boundary", dqn is not None)

    envs = {c: TradingEnv(clean[c], feats[c], discrete=True) for c in clean.columns}
    pg = train_pg_window(envs, te, PGConfig(), total_episodes=6, log_every=10000)
    check("PG train loop runs to boundary", pg is not None)

    envs = {c: TradingEnv(clean[c], feats[c], discrete=False) for c in clean.columns}
    a2c = train_a2c_window(envs, te, A2CConfig(), total_steps=400, log_every=10000)
    check("A2C train loop runs to boundary + updates", a2c is not None and len(a2c.losses) > 0)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    test_env_last_day()
    test_pg_gradient()
    test_a2c_tanhnormal()
    test_train_loops_boundary()
    print()
    if FAIL:
        print(f"FAILED: {len(FAIL)} checks -> {FAIL}")
        sys.exit(1)
    print("ALL SMOKE CHECKS PASSED")