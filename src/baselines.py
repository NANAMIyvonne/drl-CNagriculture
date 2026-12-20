"""Baseline strategies per paper §4.2 (eq 10-12), same vol scaling & cost as RL."""

import numpy as np
import pandas as pd


def phi(x: np.ndarray | pd.Series) -> np.ndarray:
    """Bounded response function: φ(x) = x·exp(-x²/4) / 0.89."""
    x = np.asarray(x, dtype=float)
    return x * np.exp(-x**2 / 4) / 0.89


def long_only(close: pd.Series) -> pd.Series:
    """A_t = +1 always."""
    return pd.Series(1.0, index=close.index, name='long_only')


def sign_momentum(close: pd.Series, lookback: int = 252) -> pd.Series:
    """A_t = sign(p_t - p_{t-252}): 12-month time-series momentum."""
    r = close - close.shift(lookback)
    return np.sign(r).rename('sign_mom')


def macd_baseline(close: pd.Series,
                  pairs: tuple = ((8, 24), (16, 48), (32, 96))) -> pd.Series:
    """
    Multi-scale MACD baseline: A_t = φ(mean of MACD across scales).
    MACD per eq(3), φ per eq(12).
    """
    from features import macd
    macds = []
    for s, l in pairs:
        macds.append(macd(close, s, l))
    avg_macd = pd.concat(macds, axis=1).mean(axis=1)
    return pd.Series(phi(avg_macd.values), index=close.index, name='macd')


def compute_baseline_rewards(close: pd.Series, actions: pd.Series,
                             sigma_tgt_ratio: float = 0.01,
                             bp: float = 0.0020) -> pd.Series:
    """
    Compute daily rewards for a baseline using paper eq(4).
    Same vol scaling and cost structure as RL agents.

    actions: target position series A_t (aligned to close index)
    Returns reward series R_t (reward at t uses A_{t-1}).
    """
    returns = close.diff()
    vol = returns.ewm(span=60, min_periods=60).std()
    sigma_tgt = sigma_tgt_ratio * close.shift(1)

    scale = sigma_tgt / vol.shift(1)
    scaled_pos = actions.shift(1) * scale
    scaled_pos_prev = actions.shift(2) * (sigma_tgt.shift(1) / vol.shift(2))

    gross = scaled_pos * returns
    turnover = (scaled_pos - scaled_pos_prev).abs()
    cost = bp * close.shift(1) * turnover

    reward = (gross - cost) / close.shift(1)
    reward.name = actions.name
    return reward


def run_baselines(close: pd.Series, bp: float = 0.0020,
                  sigma_tgt_ratio: float = 0.01) -> dict[str, pd.Series]:
    """Run all three baselines, return dict of reward series."""
    strategies = {
        'long_only': long_only(close),
        'sign_mom': sign_momentum(close),
        'macd': macd_baseline(close),
    }
    rewards = {}
    for name, actions in strategies.items():
        rewards[name] = compute_baseline_rewards(close, actions, sigma_tgt_ratio, bp)
    return rewards
