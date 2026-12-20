"""Feature computation per paper §3.1 (eq 3) — all derived from close prices only."""

import pandas as pd
import numpy as np


def ewma_vol(returns: pd.Series, span: int = 60) -> pd.Series:
    """EWMA standard deviation of daily additive returns (paper σ_t)."""
    return returns.ewm(span=span, min_periods=span).std()


def normalized_close(close: pd.Series, window: int = 60) -> pd.Series:
    """Z-score of close over trailing window (decision D1)."""
    mean = close.rolling(window, min_periods=window).mean()
    std = close.rolling(window, min_periods=window).std()
    return (close - mean) / std


def multi_horizon_returns(close: pd.Series, vol: pd.Series,
                          horizons: tuple = (21, 42, 63, 252)) -> pd.DataFrame:
    """
    Volatility-normalized returns over multiple horizons (paper §3.1).
    r_{t-h,t} / (σ_t * sqrt(h))
    """
    out = {}
    for h in horizons:
        r = close - close.shift(h)
        out[f'ret_{h}d'] = r / (vol * np.sqrt(h))
    return pd.DataFrame(out, index=close.index)


def macd(close: pd.Series, short: int = 8, long: int = 24) -> pd.Series:
    """
    Paper eq(3): q_t = (EWM(S) - EWM(L)) / std(p_{t-63:t})
                 MACD_t = q_t / std(q_{t-252:t})
    """
    m_s = close.ewm(span=short, min_periods=short).mean()
    m_l = close.ewm(span=long, min_periods=long).mean()
    price_std = close.rolling(63, min_periods=63).std()
    q = (m_s - m_l) / price_std
    q_std = q.rolling(252, min_periods=252).std()
    return q / q_std


def macd_multi(close: pd.Series,
               pairs: tuple = ((8, 24), (16, 48), (32, 96))) -> pd.DataFrame:
    """MACD for multiple scale pairs (decision D3)."""
    out = {}
    for s, l in pairs:
        out[f'macd_{s}_{l}'] = macd(close, s, l)
    return pd.DataFrame(out, index=close.index)


def rsi(close: pd.Series, window: int = 30) -> pd.Series:
    """RSI over window days, scaled to [0,1] (decision D4: RSI/100)."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(span=window, min_periods=window).mean()
    avg_loss = loss.ewm(span=window, min_periods=window).mean()
    rs = avg_gain / avg_loss
    rsi_val = 100 - 100 / (1 + rs)
    return rsi_val / 100.0


def compute_features(close: pd.Series) -> pd.DataFrame:
    """
    Full feature set for one contract. Returns DataFrame with all features.
    Warmup: first ~280 rows will contain NaN (MACD needs 252+63 days).
    """
    returns = close.diff()
    vol = ewma_vol(returns, span=60)

    feats = pd.DataFrame(index=close.index)
    feats['norm_close'] = normalized_close(close, window=60)
    ret_df = multi_horizon_returns(close, vol)
    for col in ret_df.columns:
        feats[col] = ret_df[col]
    macd_df = macd_multi(close)
    for col in macd_df.columns:
        feats[col] = macd_df[col]
    feats['rsi'] = rsi(close, window=30)
    feats['vol'] = vol

    return feats


def compute_all_features(clean: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute features for every contract in the panel."""
    return {col: compute_features(clean[col]) for col in clean.columns}


def build_state_sequences(features: pd.DataFrame, window: int = 60) -> np.ndarray:
    """
    Build LSTM input: for each valid day t, stack features[t-59:t+1] → (60, F).
    Returns array of shape (n_valid, 60, n_features). Days with NaN are skipped.
    """
    feat_cols = [c for c in features.columns if c != 'vol']
    values = features[feat_cols].values
    n, f = values.shape
    sequences = []
    valid_indices = []

    for t in range(window - 1, n):
        chunk = values[t - window + 1: t + 1]
        if not np.isnan(chunk).any():
            sequences.append(chunk)
            valid_indices.append(t)

    if len(sequences) == 0:
        return np.empty((0, window, f)), []
    return np.stack(sequences), valid_indices


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from data_adapter import adapt

    data_path = Path(__file__).parent.parent / 'data' / 'rowdata8.xls'
    clean, _ = adapt(data_path)

    print("Computing features for all contracts...")
    all_feats = compute_all_features(clean)

    for name, feats in all_feats.items():
        valid = feats.dropna()
        print(f"  {name}: {feats.shape[1]} features, "
              f"{len(valid)} valid days (from {valid.index[0].date()})")

    # demo: build sequences for 豆粕
    feat_df = all_feats['豆粕']
    seqs, idx = build_state_sequences(feat_df, window=60)
    print(f"\n豆粕 LSTM input shape: {seqs.shape} (samples, 60 steps, {seqs.shape[2]} features)")
    print(f"Feature columns: {[c for c in feat_df.columns if c != 'vol']}")
