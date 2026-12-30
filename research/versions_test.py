"""Runs every version on made-up daily prices, to find design flaws before real ones.

The markets are inventions, so only comparisons between versions mean anything:
  no trend     prices drift up over time but contain nothing to exploit
  trending     direction persists for about two months at a time
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbandit.engine import run
from cbandit.practice import contenders
from cbandit.stats import verdict

CFG = yaml.safe_load((ROOT / "config" / "v0_1.yaml").read_text(encoding="utf-8"))
KEYS = [v["key"] for v in CFG["versions"]]
MARKETS = {"no trend": {"drift": .35, "trend": 0.}, "trending": {"drift": 0., "trend": 1.5}}
WARM, YEARS, RUNS = 721, 3, 100


def prices(T, rng, drift, trend, vols=(.50, .68), start=(60000., 2400.)):
    e = rng.standard_t(4, (T, 2)) / np.sqrt(2) @ np.array([[1, .8], [0, .6]])
    v = np.exp(.35 * np.sin(np.arange(T) / 60 + rng.uniform(0, 6)))
    way = rng.choice([-1, 1]) * np.where(np.cumsum(rng.random(T) < 1 / 60) % 2, -1, 1)
    out = []
    for j in range(2):
        d = vols[j] / np.sqrt(365) * v
        c = start[j] * np.exp(np.cumsum(d * e[:, j] + (drift + trend * way) / 365 - d**2 / 2))
        o = np.r_[start[j], c[:-1]]
        w = np.abs(rng.normal(0, .4, (T, 2))) * d[:, None]
        out.append({"open": o, "close": c, "high": np.maximum(o, c) * (1 + w[:, 0]),
                    "low": np.minimum(o, c) * (1 - w[:, 1]), "ok": np.ones(T, bool)})
    return out


def one(job):
    market, seed = job
    T = WARM + 365 * YEARS + 1
    bars = prices(T, np.random.default_rng(seed), **MARKETS[market])
    res = run(bars, np.arange(20001, 20001 + T), CFG, WARM)
    path = {k: np.r_[1000, res["book"][k]["value"]] for k in KEYS}
    rows = {}
    for k in KEYS:
        r = np.diff(path[k]) / path[k][:-1]
        rows[k] = [r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else 0.,
                   res["accounts"][k].fees / 10 / YEARS, 100 * np.mean(res["book"][k]["invested"])]
    luck = {}
    for w in (12, 52):
        lead = {k: path[k][7 * w] - path["equal"][7 * w] for k in contenders(CFG)}
        wk = {k: np.diff(path[k][:7 * w + 1:7]) / path[k][:7 * w + 1:7][:-1] for k in KEYS}
        luck[w] = [max(lead, key=lead.get), max(lead.values()),
                   any(verdict(wk[k], wk["equal"], len(lead)) == "ahead" for k in lead)]
    return rows, luck


def main():
    lines, out = [__doc__], {}
    with Pool() as pool:
        for m in MARKETS:
            got = pool.map(one, [(m, s) for s in range(RUNS)])
            a = np.array([[r[0][k] for k in KEYS] for r in got])
            gain = a[:, :, 0] - a[:, [KEYS.index("equal")], 0]
            lines.append(f"{m}: {RUNS} runs of {YEARS} years\n  {'version':36s}"
                         "Sharpe against equal split   fees % a year   average % in coins")
            for i, v in enumerate(CFG["versions"]):
                out[f"{m}|{v['key']}"] = [float(gain[:, i].mean()), float(a[:, i, 1].mean()),
                                          float(a[:, i, 2].mean())]
                lines.append(f"  {v['name']:36s}{gain[:, i].mean():+.2f} (+/- {gain[:, i].std() / RUNS**.5:.2f})"
                             f"{a[:, i, 1].mean():20.1f}{a[:, i, 2].mean():18.0f}")
            if m == "no trend":
                first, year = [r[1][12] for r in got], [r[1][52] for r in got]
                out["luck"] = {"typical lead of the 12-week leader, pounds": float(np.median([f[1] for f in first])),
                               "12-week leader also leads after a year": float(np.mean([f[0] == y[0] for f, y in zip(first, year)])),
                               "false 'Ahead' at 12 weeks": float(np.mean([f[2] for f in first]))}
                lines += [f"  {k}: {v:.2f}" for k, v in out["luck"].items()]
            lines.append("")
    res = Path(__file__).parent / "results"
    (res / "versions_results.txt").write_text("\n".join(lines), encoding="utf-8")
    (res / "versions_results.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
