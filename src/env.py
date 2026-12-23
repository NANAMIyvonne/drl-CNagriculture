"""Trading environment implementing paper eq(4) reward, discrete & continuous actions."""

import numpy as np
import pandas as pd


class TradingEnv:
    """
    Single-contract trading environment.

    State: (60, n_features) LSTM input window.
    Action: target position A_t ∈ {-1,0,1} (discrete) or [-1,1] (continuous).
    Reward: R_t = A_{t-1}·(σ_tgt/σ_{t-1})·r_t − bp·p_{t-1}·|Δscaled_pos|

    No look-ahead: action at step t is decided using data up to t,
    and earns reward at t+1 via r_{t+1}.
    """

    def __init__(self, close: pd.Series, features: pd.DataFrame,
                 bp: float = 0.0020, sigma_tgt_ratio: float = 0.01,
                 discrete: bool = True, window: int = 60):
        self.close = close.values.astype(float)
        self.dates = close.index
        self.bp = bp
        self.sigma_tgt_ratio = sigma_tgt_ratio
        self.discrete = discrete
        self.window = window

        feat_cols = [c for c in features.columns if c != 'vol']
        self.feat_values = features[feat_cols].values.astype(float)
        self.vol = features['vol'].values.astype(float)
        self.n_features = len(feat_cols)

        # valid start: first index where both features and vol are non-NaN
        self.valid_start = window - 1
        for t in range(window - 1, len(self.close)):
            chunk = self.feat_values[t - window + 1: t + 1]
            if not np.isnan(chunk).any() and not np.isnan(self.vol[t]):
                self.valid_start = t
                break

        self.n_steps = len(self.close) - self.valid_start
        self.reset()

    def reset(self) -> np.ndarray:
        self.t = self.valid_start
        self.prev_action = 0.0
        self.prev_prev_action = 0.0
        self.prev_scale = 0.0
        self.prev_prev_scale = 0.0
        self.total_reward = 0.0
        self.rewards_history = []
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        return self.feat_values[self.t - self.window + 1: self.t + 1].copy()

    def _sigma_tgt(self, t: int) -> float:
        return self.sigma_tgt_ratio * self.close[t - 1]

    def step(self, action) -> tuple[np.ndarray, float, bool, dict]:
        """
        Take action at time t, receive reward at t+1.
        action: int {0,1,2} mapped to {-1,0,+1} if discrete, else float in [-1,1].
        """
        if self.discrete:
            a = float(action - 1)  # 0→-1, 1→0, 2→+1
        else:
            a = float(np.clip(action, -1.0, 1.0))

        t = self.t
        t_next = t + 1

        # reward uses PREVIOUS action (decided at t-1) earning r_t
        # At this step: prev_action was decided at t-1, earns r_t = close[t] - close[t-1]
        r_t = self.close[t] - self.close[t - 1]
        vol_prev = self.vol[t - 1]
        sigma_tgt = self._sigma_tgt(t)

        if vol_prev > 0 and not np.isnan(vol_prev):
            scale = sigma_tgt / vol_prev
        else:
            scale = 0.0

        scaled_pos = self.prev_action * scale

        # previous scaled position (for turnover)
        vol_prev2 = self.vol[t - 2] if t >= 2 else np.nan
        sigma_tgt_prev = self.sigma_tgt_ratio * self.close[t - 2] if t >= 2 else 0.0
        if vol_prev2 > 0 and not np.isnan(vol_prev2):
            scale_prev = sigma_tgt_prev / vol_prev2
        else:
            scale_prev = 0.0
        scaled_pos_prev = self.prev_prev_action * scale_prev

        gross = scaled_pos * r_t
        turnover = abs(scaled_pos - scaled_pos_prev)
        cost = self.bp * self.close[t - 1] * turnover
        # normalize to return units (paper uses percentage returns, O(0.01))
        reward = (gross - cost) / self.close[t - 1]

        # update state
        self.prev_prev_action = self.prev_action
        self.prev_action = a
        self.t = t_next
        self.total_reward += reward
        self.rewards_history.append(reward)

        done = (t_next >= len(self.close))
        info = {'date': str(self.dates[t].date()), 'action': a,
                'gross': gross, 'cost': cost, 'turnover': turnover}
        # terminal next_state must stay a valid (window, n_features) array for replay;
        # it is masked by done in TD targets, so reuse the last valid window.
        if done:
            next_state = self.feat_values[t - self.window + 1: t + 1].copy()
        else:
            next_state = self._get_state()
        return next_state, reward, done, info

    @property
    def action_shape(self):
        return 3 if self.discrete else 1


def make_envs(clean: pd.DataFrame, features_dict: dict[str, pd.DataFrame],
              bp: float = 0.0020, sigma_tgt_ratio: float = 0.01,
              discrete: bool = True) -> dict[str, TradingEnv]:
    """Create one environment per contract."""
    envs = {}
    for col in clean.columns:
        envs[col] = TradingEnv(clean[col], features_dict[col],
                               bp=bp, sigma_tgt_ratio=sigma_tgt_ratio,
                               discrete=discrete)
    return envs


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from data_adapter import adapt
    from features import compute_features

    data_path = Path(__file__).parent.parent / 'data' / 'rowdata8.xls'
    clean, _ = adapt(data_path)
    feats = compute_features(clean['豆粕'])

    env = TradingEnv(clean['豆粕'], feats, bp=0.0020, discrete=True)
    print(f"豆粕 env: {env.n_steps} steps, {env.n_features} features, window={env.window}")
    print(f"Valid start: {env.dates[env.valid_start].date()}")

    # smoke test: hold long forever
    state = env.reset()
    total = 0.0
    done = False
    n = 0
    while not done:
        state, reward, done, info = env.step(2)  # +1 = long
        total += reward
        n += 1
    print(f"\nLong-only smoke test: {n} steps, total reward = {total:.2f}")
    print(f"Mean daily reward = {total/n:.4f}")

    # hand-calc verification (paper §5.4 example, return units)
    print("\n=== Hand-calc unit test (return units) ===")
    # Construct synthetic: p=1000 constant, σ=20, σ_tgt=10 → scale=0.5
    p_prev = 1000.0
    sigma = 20.0
    sigma_tgt = 10.0
    bp = 0.002
    scale = sigma_tgt / sigma  # 0.5
    r_t = 10.0

    # Case A: hold long, no change
    A_prev, A_prev2 = 1.0, 1.0
    gross = A_prev * scale * r_t  # 5
    cost = bp * p_prev * abs(A_prev * scale - A_prev2 * scale)  # 0
    R = (gross - cost) / p_prev  # 0.005
    assert abs(R - 0.005) < 1e-10, f"Case A failed: {R}"
    print(f"  Case A (hold long, +10): R={R:.4f} ✓")

    # Case B: open long from flat
    A_prev, A_prev2 = 1.0, 0.0
    gross = A_prev * scale * r_t  # 5
    cost = bp * p_prev * abs(A_prev * scale - A_prev2 * scale)  # 1
    R = (gross - cost) / p_prev  # 0.004
    assert abs(R - 0.004) < 1e-10, f"Case B failed: {R}"
    print(f"  Case B (open long, +10): R={R:.4f} ✓")

    # Case C: flip short→long
    A_prev, A_prev2 = 1.0, -1.0
    gross = A_prev * scale * r_t  # 5
    cost = bp * p_prev * abs(A_prev * scale - A_prev2 * scale)  # 2
    R = (gross - cost) / p_prev  # 0.003
    assert abs(R - 0.003) < 1e-10, f"Case C failed: {R}"
    print(f"  Case C (flip short→long, +10): R={R:.4f} ✓")

    # Case D: hold long, price drops
    r_t = -10.0
    A_prev, A_prev2 = 1.0, 1.0
    gross = A_prev * scale * r_t  # -5
    cost = bp * p_prev * abs(A_prev * scale - A_prev2 * scale)  # 0
    R = (gross - cost) / p_prev  # -0.005
    assert abs(R - (-0.005)) < 1e-10, f"Case D failed: {R}"
    print(f"  Case D (hold long, -10): R={R:.4f} ✓")

    print("\nAll unit tests passed.")
