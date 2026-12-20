"""Evaluation: nine metrics, portfolio construction, cost sweep (paper §4.4)."""

import numpy as np
import pandas as pd


TRADING_DAYS = 252


def metrics(rewards: pd.Series) -> dict[str, float]:
    """
    Nine performance metrics per paper §4.4.
    rewards: daily additive reward series (after cost).
    Annualized: mean×252, std×√252. No risk-free subtraction.
    """
    r = rewards.dropna()
    if len(r) < 10:
        return {k: np.nan for k in
                ['E(R)', 'Std', 'DD', 'Sharpe', 'Sortino', 'MDD', 'Calmar', '%+ve', 'AveP/AveL']}

    mean_r = r.mean()
    std_r = r.std(ddof=1)
    downside = r[r < 0].std(ddof=1) if (r < 0).sum() > 1 else 0.0

    ann_ret = mean_r * TRADING_DAYS
    ann_std = std_r * np.sqrt(TRADING_DAYS)
    ann_dd = downside * np.sqrt(TRADING_DAYS)

    sharpe = ann_ret / ann_std if ann_std > 0 else np.nan
    sortino = ann_ret / ann_dd if ann_dd > 0 else np.nan

    # MDD on cumulative additive curve (decision D11)
    cum = r.cumsum()
    running_max = cum.cummax()
    drawdown = cum - running_max
    mdd = float(drawdown.min())

    calmar = ann_ret / abs(mdd) if mdd < 0 else np.nan

    pct_positive = float((r > 0).mean())
    ave_profit = float(r[r > 0].mean()) if (r > 0).any() else 0.0
    ave_loss = float(r[r < 0].mean()) if (r < 0).any() else 0.0
    pl_ratio = abs(ave_profit / ave_loss) if ave_loss != 0 else np.nan

    return {
        'E(R)': ann_ret,
        'Std': ann_std,
        'DD': ann_dd,
        'Sharpe': sharpe,
        'Sortino': sortino,
        'MDD': mdd,
        'Calmar': calmar,
        '%+ve': pct_positive,
        'AveP/AveL': pl_ratio,
    }


def equal_weight_portfolio(reward_dict: dict[str, pd.Series]) -> pd.Series:
    """Equal-weight average of per-contract rewards (paper §4.4)."""
    df = pd.DataFrame(reward_dict)
    return df.mean(axis=1).rename('portfolio')


def vol_target_scale(portfolio: pd.Series, target_ann_vol: float = 1.0,
                     span: int = 60) -> pd.Series:
    """
    Scale portfolio to target annualized vol using ex-ante EWMA estimate.
    target_ann_vol=1.0 mirrors paper Table 2 (Std≈0.97).
    """
    daily_vol = portfolio.ewm(span=span, min_periods=span).std()
    ann_vol = daily_vol * np.sqrt(TRADING_DAYS)
    scale = target_ann_vol / ann_vol
    scale = scale.clip(upper=5.0)  # cap leverage
    return (portfolio * scale.shift(1)).rename('portfolio_vol_scaled')


def cost_sweep(reward_dict: dict[str, pd.Series], close_panel: pd.DataFrame,
               actions_dict: dict[str, pd.Series],
               bp_list: list[float], sigma_tgt_ratio: float = 0.01) -> pd.DataFrame:
    """
    Recompute portfolio Sharpe at different cost levels.
    actions_dict: {strategy_name: {contract: actions_series}}
    """
    from baselines import compute_baseline_rewards
    rows = []
    for bp in bp_list:
        rewards = {}
        for contract in close_panel.columns:
            for strat, act_dict in actions_dict.items():
                if contract in act_dict:
                    r = compute_baseline_rewards(
                        close_panel[contract], act_dict[contract], sigma_tgt_ratio, bp)
                    key = f'{strat}_{contract}'
                    rewards[key] = r
        # group by strategy
        for strat in actions_dict:
            strat_rewards = {k: v for k, v in rewards.items() if k.startswith(strat)}
            port = equal_weight_portfolio(strat_rewards)
            m = metrics(port)
            rows.append({'bp': bp * 10000, 'strategy': strat, 'Sharpe': m['Sharpe'],
                         'E(R)': m['E(R)']})
    return pd.DataFrame(rows)


def metrics_table(reward_dict: dict[str, pd.Series]) -> pd.DataFrame:
    """Compute metrics for each strategy/contract, return as DataFrame."""
    rows = {}
    for name, r in reward_dict.items():
        rows[name] = metrics(r)
    return pd.DataFrame(rows).T


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from data_adapter import adapt
    from baselines import run_baselines

    data_path = Path(__file__).parent.parent / 'data' / 'rowdata8.xls'
    clean, _ = adapt(data_path)

    print("Running baselines on all contracts (bp=20)...")
    all_rewards = {}
    for col in clean.columns:
        rewards = run_baselines(clean[col], bp=0.0020)
        for strat, r in rewards.items():
            all_rewards[f'{strat}_{col}'] = r

    # per-strategy portfolio
    print("\n=== Portfolio Metrics (equal-weight, bp=20) ===\n")
    for strat in ['long_only', 'sign_mom', 'macd']:
        strat_rewards = {k: v for k, v in all_rewards.items() if k.startswith(strat)}
        port = equal_weight_portfolio(strat_rewards)
        port_scaled = vol_target_scale(port, target_ann_vol=1.0)
        m = metrics(port_scaled)
        print(f"{strat:12s}: Sharpe={m['Sharpe']:.3f}  E(R)={m['E(R)']:.3f}  "
              f"Std={m['Std']:.3f}  MDD={m['MDD']:.3f}  %+ve={m['%+ve']:.3f}")

    # per-contract table for sign_mom
    print("\n=== Per-contract Sharpe (sign_mom, bp=20) ===\n")
    for col in clean.columns:
        r = all_rewards[f'sign_mom_{col}']
        m = metrics(r)
        print(f"  {col}: Sharpe={m['Sharpe']:.3f}")
