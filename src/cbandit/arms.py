"""The four strategies. Every value for day t uses bars up to and including day t.

Each function returns a 0/1 signal for one coin; `targets` turns signals into the share
of the account to hold, scaled down when the coin is volatile.
"""
import numpy as np

NAMES = ["momentum", "trend", "breakout", "mean_reversion"]


def ema(x, n):
    out, a = np.empty_like(x), 2.0 / (n + 1)
    out[0] = x[0]
    for t in range(1, len(x)):
        out[t] = out[t - 1] + a * (x[t] - out[t - 1])
    return out


def rolling(x, n, fn):
    out = np.full(len(x), np.nan)
    for t in range(n - 1, len(x)):
        out[t] = fn(x[t - n + 1:t + 1])
    return out


def rsi(close, n):
    d = np.diff(close, prepend=close[0])
    up = down = 0.0
    out = np.full(len(close), 50.0)
    for t in range(1, len(close)):
        up += (max(d[t], 0) - up) / n
        down += (max(-d[t], 0) - down) / n
        out[t] = 100 * up / (up + down) if up + down > 0 else 50.0
    return out


def momentum(b, days, c):
    n, sig, on = c["lookback_days"], np.zeros(len(days)), 0.0
    for t in range(len(days)):
        if t >= n and days[t] % c["check_every_days"] == 0:
            on = float(b["close"][t] > b["close"][t - n])
        sig[t] = on
    return sig


def trend(b, days, c):
    return (ema(b["close"], c["fast_ema"]) > ema(b["close"], c["slow_ema"])).astype(float)


def breakout(b, days, c):
    hi, lo, sig, on = c["entry_high_days"], c["exit_low_days"], np.zeros(len(days)), 0.0
    for t in range(hi, len(days)):
        if on and b["close"][t] < b["low"][t - lo:t].min():
            on = 0.0
        elif not on and b["close"][t] > b["high"][t - hi:t].max():
            on = 1.0
        sig[t] = on
    return sig


def mean_reversion(b, days, c):
    r = rsi(b["close"], c["rsi_days"])
    avg = rolling(b["close"], c["trend_filter_days"], np.mean)
    sig, on, held = np.zeros(len(days)), 0.0, 0
    for t in range(len(days)):
        if on:
            held += 1
            if r[t] > c["sell_above"] or held >= c["max_hold_days"]:
                on = 0.0
        elif avg[t] == avg[t] and r[t] < c["buy_below"] and b["close"][t] > avg[t]:
            on, held = 1.0, 0
        sig[t] = on
    return sig


def targets(bars, days, cfg, warmup=200):
    """bars: one dict of arrays per coin. Returns signals (day, arm, coin) and sizes (day, coin)."""
    s = cfg["sizing"]
    sig = np.zeros((len(days), len(NAMES), len(bars)))
    size = np.zeros((len(days), len(bars)))
    for j, b in enumerate(bars):
        lr = np.diff(np.log(b["close"]), prepend=np.log(b["close"][0]))
        vol = rolling(lr, s["vol_lookback_days"], lambda v: v.std(ddof=1)) * np.sqrt(365)
        size[:, j] = s["share_per_coin"] * np.minimum(
            1.0, s["arm_vol_target"] / np.maximum(np.nan_to_num(vol, nan=9.9), 1e-6))
        for i, name in enumerate(NAMES):
            sig[:, i, j] = globals()[name](b, days, cfg["arms"][name])
    sig[:warmup] = 0
    size[:warmup] = 0
    return sig, size
