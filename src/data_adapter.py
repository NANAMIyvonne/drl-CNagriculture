"""Data adapter: load raw xls, detect rollover jumps, apply ratio adjustment."""

import pandas as pd
import numpy as np
from pathlib import Path


CONTRACT_NAMES = ['豆一', '豆二', '豆粕', '豆油', '玉米', '棕榈油', '白糖', '菜油']

ASSET_CLASS = {name: 'commodity' for name in CONTRACT_NAMES}


def load_raw(path: str | Path) -> pd.DataFrame:
    """Load the 钢联 xls file into a date-indexed DataFrame of close prices."""
    df = pd.read_excel(path, header=None, skiprows=2)
    df.columns = ['date'] + CONTRACT_NAMES
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index('date').sort_index()
    df = df.astype(float)
    # forward-fill isolated internal NaN (e.g. 菜油 2008-01-11)
    df = df.ffill()
    return df


def detect_jumps(prices: pd.Series, threshold: float = 0.08) -> pd.DatetimeIndex:
    """Return dates where |daily return| > threshold (likely rollover artifacts)."""
    ret = prices.pct_change()
    return ret.index[ret.abs() > threshold]


def ratio_adjust(prices: pd.Series, threshold: float = 0.08) -> tuple[pd.Series, list[dict]]:
    """
    Backward ratio adjustment: eliminate artificial rollover jumps.

    For each jump day t (|return| > threshold), multiply all prices before t
    by p[t]/p[t-1], processing newest-to-oldest so factors accumulate correctly.

    Returns adjusted series and a log of adjustments made.
    """
    adj = prices.copy().values.astype(float)
    dates = prices.index
    ret = pd.Series(adj, index=dates).pct_change()
    jump_mask = ret.abs() > threshold
    jump_indices = np.where(jump_mask.values)[0]

    log = []
    # process newest to oldest
    for idx in sorted(jump_indices, reverse=True):
        if idx == 0:
            continue
        factor = adj[idx] / adj[idx - 1]
        adj[:idx] *= factor
        log.append({
            'date': str(dates[idx].date()),
            'raw_return': float(ret.iloc[idx]),
            'factor': float(factor),
        })

    adjusted = pd.Series(adj, index=dates, name=prices.name)
    return adjusted, log


def adapt(path: str | Path, threshold: float = 0.08) -> tuple[pd.DataFrame, dict]:
    """
    Full pipeline: load raw -> ratio adjust each contract -> return clean panel.

    Returns:
        clean: DataFrame (date x contract) of adjusted close prices
        report: dict with adjustment logs and quality stats
    """
    raw = load_raw(path)
    clean = pd.DataFrame(index=raw.index)
    report = {'contracts': {}, 'threshold': threshold}

    for col in raw.columns:
        adjusted, log = ratio_adjust(raw[col], threshold)
        clean[col] = adjusted
        # verify: no jumps remain
        residual = adjusted.pct_change().abs()
        max_residual = float(residual.max())
        report['contracts'][col] = {
            'n_adjustments': len(log),
            'max_residual_return': max_residual,
            'adjustments': log,
            'start': str(adjusted.dropna().index[0].date()),
            'end': str(adjusted.dropna().index[-1].date()),
            'n_days': int(adjusted.notna().sum()),
        }

    report['asset_classes'] = ASSET_CLASS
    return clean, report


def save_clean(clean: pd.DataFrame, path: str | Path):
    """Save adjusted panel to csv for downstream use."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(path)


if __name__ == '__main__':
    import json
    import sys
    sys.stdout.reconfigure(encoding='utf-8')

    data_path = Path(__file__).parent.parent / 'data' / 'rowdata8.xls'
    clean, report = adapt(data_path)

    print(f"Clean panel: {clean.shape[0]} days x {clean.shape[1]} contracts")
    print(f"Date range: {clean.index[0].date()} ~ {clean.index[-1].date()}")
    print()
    for name, info in report['contracts'].items():
        print(f"{name}: {info['n_adjustments']} adjustments, "
              f"max residual {info['max_residual_return']*100:.2f}%, "
              f"{info['n_days']} days")

    out_path = Path(__file__).parent.parent / 'data' / 'clean_panel.csv'
    save_clean(clean, out_path)
    print(f"\nSaved: {out_path}")

    # save adjustment log
    log_path = Path(__file__).parent.parent / 'runs' / 'adjustment_log.json'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Log: {log_path}")
