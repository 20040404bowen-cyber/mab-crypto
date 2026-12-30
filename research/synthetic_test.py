"""Compare selection policies on simulated markets, then measure how often the
advantage would be detected. The true Sharpe ratios are chosen inputs, not estimates."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbandit.bandit import DiscountedTS, rebalance

S, T, K = 200, 520, 4                     # histories, weeks, arms
VOL = 0.40 / np.sqrt(52)
WORLDS = ["equal", "fixed_best", "slow", "fast"]
POLICIES = ["equal_weight", "fixed_share_band", "dts_full", "dts_full_band",
            "ctx_ts_full_band", "dts_bandit", "sw_ucb", "linucb", "oracle"]


def world(kind, rng):
    reg = np.zeros((S, T), int)
    if kind == "equal":
        sh = np.full((S, T, K), .3)
    elif kind == "fixed_best":
        sh = np.broadcast_to(np.array([.9, .3, .1, -.1]), (S, T, K)).copy()
    else:                                 # the best arm is redrawn at random times
        mean_weeks = {"slow": 78, "fast": 13}[kind]
        r = rng.integers(0, K, S)
        for t in range(T):
            change = rng.random(S) < 1 / mean_weeks
            r = np.where(change, rng.integers(0, K, S), r)
            reg[:, t] = r
        sh = np.full((S, T, K), -.1)
        np.put_along_axis(sh, reg[..., None], 1.5, -1)
    df = 5
    sc = np.sqrt((df - 2) / df)
    e = (np.sqrt(.5) * rng.standard_t(df, (S, T, 1)) * sc
         + np.sqrt(.5) * rng.standard_t(df, (S, T, K)) * sc)
    ret = VOL * (sh / np.sqrt(52) + e)
    ctx = np.where(rng.random((S, T)) < .5, reg, rng.integers(0, K, (S, T)))
    if kind in ("equal", "fixed_best"):
        ctx = rng.integers(0, K, (S, T))
    return ret, sh, ctx


def onehot(a):
    return np.eye(K)[a]


def run(name, ret, sh, ctx, seed=5):
    rng = np.random.default_rng(seed)
    w, W = np.zeros((S, K)), np.zeros((S, T, K))
    g, n, s, hist = .974, np.zeros((S, K)), np.zeros((S, K)), []
    A, B = np.zeros((S, K, K)), np.zeros((S, K, K))
    dts, fs, ix = DiscountedTS((S, K), seed=seed), np.full((S, K), 1 / K), np.arange(S)
    for t in range(T):
        c = ctx[:, t]
        if name == "equal_weight":
            w = np.full((S, K), 1 / K)
        elif name == "oracle":
            w = onehot(sh[:, t].argmax(-1))
        elif name == "dts_full":
            w = dts.weights()
        elif name == "dts_full_band":
            w = rebalance(w, dts.weights())
        elif name == "dts_full_single":   # sees every arm but plays only one
            mu, sd = dts.posterior()
            w = onehot((mu + sd * rng.standard_normal((S, K))).argmax(-1))
        elif name == "dts_bandit":        # sees only the arm it plays
            w = onehot((s / (n + 1) + rng.standard_normal((S, K)) / np.sqrt(n + 1)).argmax(-1))
        elif name == "sw_ucb":
            if hist:
                a = np.stack([h[0] for h in hist[-52:]])
                r = np.stack([h[1] for h in hist[-52:]])
                N = a.sum(0)
                m = (a * r).sum(0) / np.maximum(N, 1)
                u = np.where(N > 0, m + np.sqrt(2 * np.log(min(t + 1, 52)) / np.maximum(N, 1)), 1e9)
            else:
                u = rng.random((S, K))
            w = onehot((u + 1e-9 * rng.random((S, K))).argmax(-1))
        elif name == "linucb":
            nn, ss = A[ix, :, c], B[ix, :, c]
            w = onehot((ss / (nn + 1) + 1 / np.sqrt(nn + 1) + 1e-9 * rng.random((S, K))).argmax(-1))
        elif name == "ctx_ts_full_band":
            nn, ss = A[ix, :, c], B[ix, :, c]
            th = ss / (nn + 26) + rng.standard_normal((200, S, K)) / np.sqrt(nn + 26)
            b, ok = th.argmax(-1), th.max(-1) > 0
            w = rebalance(w, np.stack([((b == i) & ok).mean(0) for i in range(K)], -1))
        elif name == "fixed_share_band":
            w = rebalance(w, fs) if t else fs.copy()
        W[:, t] = w
        x = ret[:, t] / VOL
        rc = np.clip(x, -3, 3)
        dts.update(x)
        hist.append((w, rc))
        if name == "dts_bandit":
            n, s = g * n + w, g * s + w * rc
        if name == "linucb":
            A *= .995; B *= .995
            A[ix, :, c] += w; B[ix, :, c] += w * rc
        if name == "ctx_ts_full_band":
            A *= .99; B *= .99
            A[ix, :, c] += 1; B[ix, :, c] += rc
        if name == "fixed_share_band":
            v = fs * np.exp(.10 * rc)
            v /= v.sum(-1, keepdims=True)
            fs = .98 * v + .02 / K
    return W


def pnl(W, ret, cost):
    prev = np.concatenate([np.zeros((S, 1, K)), W[:, :-1]], 1)
    turn = np.abs(W - prev).sum(-1)
    return (W * ret).sum(-1) - .5 * cost * turn, turn   # arms hold coins half the time


def sharpe(p):
    return p.mean(1) / p.std(1) * np.sqrt(52)


def main():
    out, lines = {}, ["Synthetic results. Sharpe ratios are averages over "
                      f"{S} ten-year histories; costs are per side.", ""]
    for kind in WORLDS:
        ret, sh, ctx = world(kind, np.random.default_rng(11))
        W = {p: run(p, ret, sh, ctx) for p in POLICIES}
        base = {c: sharpe(pnl(W["equal_weight"], ret, c)[0]) for c in (0., .001, .006)}
        lines.append(f"{kind}: policy, Sharpe at 0.60%, gain over equal weight, turnover a year")
        for p in POLICIES:
            for c in (0., .001, .006):
                x, turn = pnl(W[p], ret, c)
                sr = sharpe(x)
                out[f"{kind}|{p}|{c}"] = [float(sr.mean()), float((sr - base[c]).mean()),
                                          float(turn[:, 1:].mean() * 52)]
            r = out[f"{kind}|{p}|0.006"]
            lines.append(f"  {p:18s} {r[0]:6.2f} {r[1]:+6.2f} {r[2]:6.1f}")
        a, b = pnl(W["dts_full_band"], ret, .006)[0], pnl(W["equal_weight"], ret, .006)[0]
        for y in (3, 5, 10):              # how often a 5% one-sided test would pass
            p, q = a[:, -52 * y:], b[:, -52 * y:]
            sa, sb = p.mean(1) / p.std(1), q.mean(1) / q.std(1)
            r = np.array([np.corrcoef(i, j)[0, 1] for i, j in zip(p, q)])
            se = np.sqrt((2 * (1 - r) + .5 * (sa**2 + sb**2 - 2 * sa * sb * r**2)) / (52 * y))
            hit = float(((sa - sb) / se > 1.645).mean())
            out[f"{kind}|power|{y}"] = hit
            lines.append(f"  detected with {y:2d} years of data: {hit:.0%}")
        lines.append("")
    res = Path(__file__).parent / "results"
    res.mkdir(exist_ok=True)
    (res / "synthetic_results.json").write_text(json.dumps(out, indent=1))
    (res / "synthetic_results.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
