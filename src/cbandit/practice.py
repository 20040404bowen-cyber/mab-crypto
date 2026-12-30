"""Runs a practice round: public daily prices in, tracker page out. Pretend money only.

Nothing here can place an order: it only reads Kraken's public price list. Every version
is replayed from the round's first day each time, so missing a few days loses nothing.
"""
import argparse, csv, datetime as dt, hashlib, json, sys, time, urllib.request, webbrowser
from pathlib import Path
import numpy as np
import yaml
from .arms import NAMES
from .engine import LABEL, run
from .stats import verdict
from .tracker import page

ROOT = Path(__file__).resolve().parents[2]
API = "https://api.kraken.com/0/public/OHLC?interval=1440&pair="
SYMBOL = {"BTC": "XBT", "ETH": "ETH"}
DAY, EPOCH = 86400, dt.date(1970, 1, 1)
NEWEST = "v0_2.yaml"                      # settings for a new round; a running round keeps its own
iso = lambda d: (EPOCH + dt.timedelta(days=int(d))).isoformat()


class Stop(RuntimeError):
    """A problem to show the user in plain words."""


def fetch(pair, api, today):
    """Closed daily bars, plus the opening price of the day in progress if it has traded."""
    req = urllib.request.Request(api + pair, headers={"User-Agent": "cbandit-practice/0.1"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.load(r)
            break
        except (OSError, ValueError) as e:
            if attempt == 3:
                raise Stop(f"Could not get prices from Kraken ({e}). Nothing was changed. "
                           "Check the internet connection and run this again.")
            time.sleep(2 * (attempt + 1))
    if data.get("error"):
        raise Stop(f"Kraken replied with an error: {data['error']}. Try again later.")
    rows = next(v for k, v in data["result"].items() if k != "last")
    bars, opening = {}, None
    for t, o, h, l, c, _, v, n in rows:
        d = int(t) // DAY
        if d < today:
            bars[d] = [float(o), float(h), float(l), float(c), float(v), int(n)]
        elif d == today and int(n) > 0:
            opening = float(o)
    return bars, opening


def merge(path, fresh):
    """Saved bars are never changed. Returns all bars and how many Kraken has since revised."""
    saved = {}
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                saved[int(row["day"])] = [float(row[k]) for k in
                                          ("open", "high", "low", "close", "volume")] + [int(row["trades"])]
        if fresh and min(fresh) > max(saved) + 1:
            raise Stop("Too long has passed since the last run, so some days can't be fetched.")
    revised = sum(d in saved and abs(b[3] / saved[d][3] - 1) > 1e-4 for d, b in fresh.items())
    both = {**fresh, **saved}
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["day", "open", "high", "low", "close", "volume", "trades"])
        w.writerows([d, *both[d]] for d in sorted(both))
    tmp.replace(path)
    return both, revised


def arrays(books):
    """Line both coins up on one calendar. A missing day repeats the last close, untraded."""
    first, last = max(min(b) for b in books), min(max(b) for b in books)
    days, out = np.arange(first, last + 1), []
    for b in books:
        col = {k: [] for k in ("open", "high", "low", "close", "ok")}
        prev = b[first][3]
        for d in days:
            o, h, l, c, _, n = b.get(int(d), [prev] * 4 + [0, 0])
            for k, x in zip(col, (o, h, l, c, n > 0)):
                col[k].append(x)
            prev = c
        out.append({k: np.array(v) for k, v in col.items()})
    return out, days


def contenders(cfg):
    """Versions that get a verdict against the equal split."""
    return [v["key"] for v in cfg["versions"]
            if v["kind"] not in ("cash", "hold", "hold_same_risk") and v["key"] != "equal"]


def summarise(res, cfg, rnd, days, forming, checks):
    money, vs = cfg["practice"]["start_money"], cfg["versions"]
    closed = len(days) - (rnd["start_day"] - days[0])            # finished practice days
    series = {}
    for v in vs:
        x = [money] + [float(i) for i in res["book"][v["key"]]["value"]]
        if forming:
            after = x.pop()                                      # same moment, after fees
            x[-1] = after
        series[v["key"]] = x
    weekly = {k: np.diff(x[::7]) / np.array(x[::7])[:-1] for k, x in series.items()}
    judged = contenders(cfg)
    rows = []
    for v in vs:
        k, a, b, x = v["key"], res["accounts"][v["key"]], res["book"][v["key"]], series[v["key"]]
        top = np.maximum.accumulate(x)
        note = b["note"][-1] if b["note"] else "ok"
        rows.append({"key": k, "name": v["name"], "kind": v["kind"], "value": x[-1],
                     "gain": x[-1] / money - 1, "vs_equal": x[-1] - series["equal"][-1],
                     "fall": float((1 - np.array(x) / top).max()),
                     "invested": b["invested"][-1] if b["invested"] else 0.0,
                     "trades": len(a.trades), "fees": a.fees,
                     "status": "" if note == "ok" else note.split(":")[0].lower(),
                     "verdict": verdict(weekly[k], weekly["equal"], len(judged),
                                        cfg["practice"]["weeks"]) if k in judged else ""})
    run_of_losses = 0
    for r in weekly["main"]:
        run_of_losses = run_of_losses + 1 if r < 0 else 0
    coins = cfg["market"]["coins"]
    trades = [{"date": iso(t["day"]), "version": v["name"], "key": v["key"], "coin": coins[t["coin"]],
               "amount": t["amount"], "fee": t["fee"], "why": t["why"]}
              for v in vs for t in res["accounts"][v["key"]].trades]
    return {"round": rnd["round"], "started": iso(rnd["start_day"]), "money": money,
            "weeks": cfg["practice"]["weeks"], "days_done": int(closed),
            "as_of": iso(days[-1] + 1), "dates": [iso(rnd["start_day"] + i) for i in range(closed + 1)],
            "series": series, "rows": rows, "strategies": [LABEL[n] for n in NAMES],
            "splits": [{"date": iso(s["day"]), **{k: s[k] for k in s if k != "day"}} for s in res["splits"]],
            "signals": res["signals"][-1].tolist(), "coins": coins,
            "trades": sorted(trades, key=lambda t: t["date"], reverse=True),
            "cost": cfg["costs"]["taker_fee"] + cfg["costs"]["spread_and_slippage"],
            "losing_weeks": run_of_losses, "losing_alert": cfg["risk"]["losing_weeks_alert"],
            "checks": checks}


def ledger(path, data):
    """Earlier days must come out the same every time. Returns how many did not."""
    now = {d: [round(data["series"][r["key"]][i], 4) for r in data["rows"]]
           for i, d in enumerate(data["dates"][:-1])}            # the last day may still gain fees
    old = {}
    if path.exists():
        with open(path, newline="") as f:
            old = {r[0]: [float(x) for x in r[1:]] for r in list(csv.reader(f))[1:]}
    changed = sum(not np.allclose(now.get(d, [np.nan]), v, atol=.0051) for d, v in old.items()
                  if len(v) == len(data["rows"]))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date"] + [r["key"] for r in data["rows"]])
        for d in sorted({**now, **old}):
            w.writerow([d] + (old.get(d) or now[d]))
    return changed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true", help="start a round without asking")
    ap.add_argument("--new-round", action="store_true", help="keep the old round and begin another")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--auto", action="store_true", help="scheduled run: never asks, never opens a page")
    ap.add_argument("--home", default=str(ROOT / "practice"), help=argparse.SUPPRESS)
    ap.add_argument("--config", help=argparse.SUPPRESS)
    ap.add_argument("--api", default=API, help=argparse.SUPPRESS)
    ap.add_argument("--today", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    try:
        return go(a)
    except Stop as e:
        print(f"\nSTOPPED: {e}")
        return 1


def go(a):
    home = Path(a.home)
    rounds = sorted(home.glob("round_*/round.json"), key=lambda p: int(p.parent.name.split("_")[1]))
    name = NEWEST if a.new_round or not rounds else \
        json.loads(rounds[-1].read_text()).get("config", "v0_1.yaml")
    text = Path(a.config or ROOT / "config" / name).read_text(encoding="utf-8")
    cfg = yaml.safe_load(text)
    sha = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]
    today = a.today if a.today is not None else int(time.time()) // DAY
    if a.auto and (a.new_round or not rounds):
        raise Stop("No practice round has been started yet. Run 3_practice_round.bat first.")
    if rounds and not a.new_round:
        folder = rounds[-1].parent
        rnd = json.loads(rounds[-1].read_text())
        if rnd["settings"] != sha:
            raise Stop("The settings file has changed since this round began, which would make "
                       "the comparison unfair. Put it back, or start a new round.")
    else:
        rnd = {"round": len(rounds) + 1, "start_day": today + 1, "settings": sha,
               "config": name}
        folder = home / f"round_{rnd['round']}"
        cost = cfg["costs"]["taker_fee"] + cfg["costs"]["spread_and_slippage"]
        print(f"New practice round: {len(cfg['versions'])} versions, "
              f"£{cfg['practice']['start_money']:,} of pretend money each.")
        print(f"Assumed cost per trade: {cost:.2%}. Safety limits: halve at "
              f"{cfg['risk']['halve_at_drawdown']:.0%} down, stop at {cfg['risk']['halt_at_drawdown']:.0%}.")
        print(f"It begins at 00:00 UTC on {iso(today + 1)}. Settings are locked once it starts.")
        if not a.yes and input("\nType START to begin, or press Enter to cancel: ").strip().upper() != "START":
            print("Cancelled. Nothing was saved.")
            return 0
    coins, quote = cfg["market"]["coins"], cfg["market"]["quote"]
    got = [fetch(SYMBOL[c] + quote, a.api, today) for c in coins]
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "round.json").exists():
        (folder / "round.json").write_text(json.dumps(rnd, indent=1))
        (folder / "settings.yaml").write_text(text, encoding="utf-8")
    books, revised = zip(*(merge(folder / f"prices_{c}{quote}.csv", g[0]) for c, g in zip(coins, got)))
    bars, days = arrays(books)
    start = rnd["start_day"] - int(days[0])
    if start < 230:
        raise Stop("Kraken returned too little price history to begin.")
    ready = len(days) - start                       # practice days finished; -1 before it begins
    fresh = int(days[-1]) == today - 1
    forming = [g[1] for g in got] if fresh and all(g[1] for g in got) and ready >= 0 else None
    if ready < 0 or (ready == 0 and not forming):
        data = waiting(cfg, rnd)
    else:
        gaps = int(sum((~np.logical_and(*[b["ok"] for b in bars]))[start:]))
        checks = {"settings": sha, "missing_days": gaps, "revised": int(sum(revised)), "changed": 0,
                  "up_to_date": fresh}
        data = summarise(run(bars, days, cfg, start, forming=forming), cfg, rnd, days, forming, checks)
        checks["changed"] = ledger(folder / "daily_values.csv", data)
        with open(folder / "trades.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ["date", "version", "key", "coin", "amount", "fee", "why"])
            w.writeheader()
            w.writerows(data["trades"])
    (folder / "summary.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    out = home / "tracker.html"
    out.write_text(page(data), encoding="utf-8")
    if data["days_done"] < 0:
        print(f"\nRound {rnd['round']} is set up. It begins at 00:00 UTC on {iso(rnd['start_day'])}. "
              "Run this again any time after that.")
    else:
        for r in sorted(data["rows"], key=lambda r: -r["value"]):
            print(f"  {r['name']:36s} £{r['value']:>9,.2f}  {r['gain']:+.1%}")
    print(f"\nTracker saved: {out}")
    if not (a.no_open or a.auto):
        webbrowser.open(out.resolve().as_uri())
    return 0


def waiting(cfg, rnd):
    money = cfg["practice"]["start_money"]
    return {"round": rnd["round"], "started": iso(rnd["start_day"]), "money": money,
            "weeks": cfg["practice"]["weeks"], "days_done": -1, "as_of": None, "dates": [],
            "series": {}, "strategies": [LABEL[n] for n in NAMES], "splits": [], "signals": [],
            "coins": cfg["market"]["coins"], "trades": [], "cost": 0, "losing_weeks": 0,
            "losing_alert": 8, "checks": {},
            "rows": [{"key": v["key"], "name": v["name"], "kind": v["kind"], "value": money, "gain": 0,
                      "vs_equal": 0, "fall": 0, "invested": 0, "trades": 0, "fees": 0, "status": "",
                      "verdict": "early" if v["key"] in contenders(cfg) else ""}
                     for v in cfg["versions"]]}


if __name__ == "__main__":
    sys.exit(main())
