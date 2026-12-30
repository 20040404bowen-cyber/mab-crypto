"""Do the protected versions lose less in a crash? Made-up hourly markets, turned into daily
bars, with about two sudden crashes a year (15% to 45% within 1 to 18 hours). Crashes this
frequent are deliberate stress, not a forecast."""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbandit.engine import run

CFG = yaml.safe_load((ROOT / "config" / "v0_2.yaml").read_text(encoding="utf-8"))
SHOW, WARM, YEARS, RUNS = ["main", "safe", "equal", "safeequal"], 721, 3, 80
CFG["versions"] = [v for v in CFG["versions"] if v["key"] in SHOW]


def bars(seed, crashes):
    r, T = np.random.default_rng(seed), WARM + 365 * YEARS
    H = 24 * T
    e = r.standard_t(4, (H, 2)) / np.sqrt(2) @ np.array([[1, .8], [0, .6]])
    v = np.repeat(np.exp(.35 * np.sin(np.arange(T) / 60 + r.uniform(0, 6))), 24)
    way = np.repeat(r.choice([-1, 1]) * np.where(np.cumsum(r.random(T) < 1 / 60) % 2, -1, 1), 24)
    d = np.array([.45, .62]) / np.sqrt(8760) * v[:, None]
    x = d * e + (.25 + .75 * way[:, None]) / 8760 - d**2 / 2
    if crashes:
        for h in np.flatnonzero(r.random(H) < 2 / 8760):
            n, depth, back = int(r.integers(1, 19)), np.log(1 - r.uniform(.15, .45)), r.uniform(0, .6)
            for j, m in enumerate((1, 1.15)):
                x[h:h + n, j] += depth * m / n
                x[h + n:h + n + 120, j] -= depth * m * back / 120
    c = np.exp(np.cumsum(x, 0) + np.log([60000, 2400]))
    o = np.vstack([[60000, 2400], c[:-1]])
    day = lambda z, f: f(z.reshape(T, 24, 2), 1)
    hi, lo = day(np.maximum(o, c), np.max), day(np.minimum(o, c), np.min)
    return [{"open": o[::24, j], "close": c[23::24, j], "high": hi[:, j], "low": lo[:, j],
             "ok": np.ones(T, bool)} for j in (0, 1)]


def one(job):
    b = bars(*job)
    res = run(b, np.arange(20001, 20001 + len(b[0]["open"])), CFG, WARM)
    out = []
    for k in SHOW:
        x = np.r_[1000, res["book"][k]["value"]]
        q = np.diff(x) / x[:-1]
        out.append([-100 * q.min(), 100 * (1 - x / np.maximum.accumulate(x)).max(),
                    q.mean() / q.std() * 365**.5, 100 * max(res["book"][k]["invested"]),
                    sum(t["why"] == "Stop order hit" for t in res["accounts"][k].trades) / YEARS])
    return out


def main():
    lines = [__doc__]
    with Pool() as pool:
        for name, crashes in (("with crashes", True), ("without crashes", False)):
            a = np.array(pool.map(one, [(s, crashes) for s in range(RUNS)]))
            lines.append(f"{name}: worst day (typical / worst of all) | worst fall | Sharpe | most in coins | stops a year")
            for i, k in enumerate(SHOW):
                m = a[:, i]
                lines.append(f"  {k:10s} {np.median(m[:, 0]):5.1f}% / {m[:, 0].max():5.1f}% | {np.median(m[:, 1]):5.1f}% | "
                             f"{m[:, 2].mean():+.2f} | {m[:, 3].max():4.0f}% | {m[:, 4].mean():.1f}")
            lines.append("")
    (Path(__file__).parent / "results" / "safety_results.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
