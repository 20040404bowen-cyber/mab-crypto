"""Weekly reward for one shadow-traded arm."""
import numpy as np

def arm_reward(equity, cash_return=0.0, sigma_week=0.20 / np.sqrt(52), phi=0.25,
               peak=None):
    """equity: arm's shadow equity, from last week's close to this week's close,
    already net of fees, spread and slippage. peak: highest equity before this week."""
    equity = np.asarray(equity, float)
    peak = equity[0] if peak is None else max(peak, equity[0])
    net = equity[-1] / equity[0] - 1.0 - cash_return
    dd_before = 1.0 - equity[0] / peak
    dd_worst = 1.0 - (equity / np.maximum.accumulate(np.r_[peak, equity])[1:]).min()
    fresh_dd = max(0.0, dd_worst - dd_before)     # only new drawdown is charged
    return float(np.clip((net - phi * fresh_dd) / sigma_week, -3, 3))
