"""Paired test: does the selector beat equal weight by more than luck?"""
import numpy as np

def sharpe(x, periods=52):
    return x.mean(-1) / x.std(-1) * np.sqrt(periods)

def paired_bootstrap(selector, baseline, block=8, n=5000, seed=0):
    """Stationary bootstrap on weekly net returns; both series share the same weeks."""
    rng = np.random.default_rng(seed)
    T = len(selector)
    idx = np.empty((n, T), int)
    idx[:, 0] = rng.integers(0, T, n)
    for t in range(1, T):
        jump = rng.random(n) < 1.0 / block
        idx[:, t] = np.where(jump, rng.integers(0, T, n), (idx[:, t - 1] + 1) % T)
    diff = sharpe(selector[idx]) - sharpe(baseline[idx])
    return {"diff": float(sharpe(selector) - sharpe(baseline)),
            "lower_90": float(np.quantile(diff, 0.10)),   # one-sided 90% bound
            "p_not_better": float((diff <= 0).mean())}


def verdict(version, baseline, rivals, min_weeks=12, seed=0):
    """Plain label for the tracker. The bar rises with the number of rivals, because the
    best of many versions looks good by luck alone."""
    version, baseline = np.asarray(version, float), np.asarray(baseline, float)
    if len(version) < min_weeks:
        return "early"
    if version.std() < 1e-12 or baseline.std() < 1e-12:
        return "unclear"
    rng, T, n = np.random.default_rng(seed), len(version), 10000
    start = rng.integers(0, T, (n, -(-T // 4)))                  # blocks of 4 weeks
    idx = ((start[..., None] + np.arange(4)) % T).reshape(n, -1)[:, :T]
    a, b = version[idx], baseline[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.nan_to_num(a.mean(1) / a.std(1) - b.mean(1) / b.std(1))
    tail = 0.02 / rivals
    if np.quantile(d, tail) > 0:
        return "ahead"
    if np.quantile(d, 1 - tail) < 0:
        return "behind"
    return "unclear"
