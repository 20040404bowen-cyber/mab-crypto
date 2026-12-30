import copy, http.server, json, threading
from pathlib import Path
import numpy as np
import pytest, yaml
from cbandit import practice
from cbandit.arms import NAMES, targets
from cbandit.bandit import DiscountedTS, NoiseAwareTS
from cbandit.engine import run, stop_fill

CONFIGS = Path(__file__).resolve().parents[1] / "config"
CFG = yaml.safe_load((CONFIGS / "v0_2.yaml").read_text())
OLD = yaml.safe_load((CONFIGS / "v0_1.yaml").read_text())
D0 = 20001


def market(T, seed=0, drift=.001):
    rng, out = np.random.default_rng(seed), []
    common = rng.standard_normal(T)
    for j in range(2):
        r = drift + .03 * (.8 * common + .6 * rng.standard_normal(T))
        c = [60000, 2400][j] * np.exp(np.cumsum(r))
        o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, .002, T))
        hi = np.maximum(o, c) * (1 + abs(rng.normal(0, .01, T)))
        lo = np.minimum(o, c) * (1 - abs(rng.normal(0, .01, T)))
        out.append({"open": o, "high": hi, "low": lo, "close": c, "ok": np.ones(T, bool)})
    return out, np.arange(D0, D0 + T)


def cut(bars, n):
    return [{k: v[:n].copy() for k, v in b.items()} for b in bars]


def test_future_prices_never_change_the_past():
    bars, days = market(420)
    a = run(bars, days, CFG, 300)
    other = copy.deepcopy(bars)
    for b in other:
        for k in ("open", "high", "low", "close"):
            b[k][380:] *= np.linspace(1, 3, 40)
    z = run(other, days, CFG, 300)
    for key in a["book"]:
        assert np.allclose(a["book"][key]["value"][:80], z["book"][key]["value"][:80]), key
    assert not np.allclose(a["book"]["hold"]["value"], z["book"]["hold"]["value"])


def test_adding_days_leaves_earlier_days_alone():
    bars, days = market(420)
    full, part = run(bars, days, CFG, 300), run(cut(bars, 390), days[:390], CFG, 300)
    for key in full["book"]:
        assert np.allclose(full["book"][key]["value"][:90], part["book"][key]["value"]), key


def test_todays_fills_match_tomorrows_record():
    bars, days = market(420)
    for n in (300, 301, 340, 341, 342, 343, 344, 345, 346, 347):
        early = run(cut(bars, n), days[:n], CFG, 300, forming=[b["open"][n] for b in bars])
        later = run(cut(bars, n + 1), days[:n + 1], CFG, 300)
        for key in early["accounts"]:
            assert early["accounts"][key].trades == later["accounts"][key].trades, (n, key)


def test_every_account_balances():
    bars, days = market(700, seed=3)
    res = run(bars, days, CFG, 300)
    for key, a in res["accounts"].items():
        cash, units = 1000.0, np.zeros(2)
        for t in a.trades:
            cash -= t["amount"] + t["fee"]
            if t["why"] == "Stop order hit":
                units[t["coin"]] = 0
            else:
                units[t["coin"]] += t["amount"] / bars[t["coin"]]["open"][t["day"] - D0]
            assert np.isclose(t["fee"], abs(t["amount"]) * .009)
        assert np.isclose(cash, a.cash) and np.allclose(units, a.units, atol=1e-9), key
        assert a.cash > -1e-9 and (a.units > -1e-12).all(), key
        assert max(res["book"][key]["invested"]) <= 1 + 1e-9


def test_buy_and_hold_matches_a_hand_calculation():
    bars, days = market(420)
    res = run(bars, days, CFG, 300)
    spent = [500.0, 500.0 - 500 * .009 / 1.009 - (500 - 500 / 1.009)]
    a = res["accounts"]["hold"]
    first = [t["amount"] for t in a.trades]
    assert len(first) == 2 and np.isclose(first[0], 500) and np.isclose(first[0] * 1.009 + first[1] * 1.009, 1000)
    worth = sum(x / b["open"][300] * b["close"][-1] for x, b in zip(first, bars))
    assert np.isclose(res["book"]["hold"]["value"][-1], worth)
    assert res["book"]["cash"]["value"] == [1000.0] * 120


def test_signals_against_simple_recalculation():
    bars, days = market(420, seed=5)
    sig, size = targets(bars, days, CFG)
    c = bars[0]["close"]
    for t in range(200, 420):
        last = t - (days[t] % 5)
        if last >= 200:
            assert sig[t, 0, 0] == float(c[last] > c[last - 28])
        v = np.diff(np.log(c[t - 30:t + 1])).std(ddof=1) * np.sqrt(365)
        assert np.isclose(size[t, 0], .5 * min(1, .2 / v))
        if sig[t, 2, 0] > sig[t - 1, 2, 0] and t > 200:
            assert c[t] > bars[0]["high"][t - 55:t].max()
    held = np.convolve(sig[:, 3, 0], np.ones(6))[:420]
    assert held.max() <= 5 and sig[:200].sum() == 0


def test_missing_day_is_never_traded():
    bars, days = market(420)
    for b in bars:
        b["ok"][310:313] = False
    res = run(bars, days, CFG, 300)
    assert not {t["day"] - D0 for a in res["accounts"].values() for t in a.trades} & {310, 311, 312}


def test_stop_order_sells_at_the_stop_and_waits_a_day():
    bars, days = market(420, drift=.004)
    free = run(bars, days, CFG, 300)["book"]["safeequal"]["invested"]
    t = next(i for i in range(5, 100) if min(free[i - 2:i + 3]) > .1)
    for b in bars:                                  # a 30% crash and full recovery inside one day
        b["low"][300 + t] = b["open"][300 + t] * .7
    res = run(bars, days, CFG, 300)
    hits = [x for x in res["accounts"]["safeequal"].trades if x["why"] == "Stop order hit"]
    assert 300 + t in {x["day"] - D0 for x in hits}
    assert res["book"]["safeequal"]["invested"][t] == 0 == res["book"]["safeequal"]["invested"][t + 1]
    assert res["book"]["safeequal"]["invested"][t + 2] > 0
    level = .9 * bars[0]["open"][300 + t]
    assert np.isclose(stop_fill(level, .7 / .9 * level, CFG["costs"]["stop_slippage"]), level * (1 - .005 - .2 * (1 - .7 / .9)))
    assert not [x for x in res["accounts"]["equal"].trades if x["why"] == "Stop order hit"]


def test_cap_and_half_trust():
    bars, days = market(700, drift=.004)
    for b in bars:                                  # very calm prices ask for large positions
        for k in ("open", "high", "low", "close"):
            b[k] = b[k][0] * (b[k] / b[k][0]) ** .3
    res = run(bars, days, CFG, 300)
    # rebalanced once a day, so one day's price rise can carry it a little over the 35% cap
    assert max(res["book"]["safe"]["invested"]) < .42 and max(res["book"]["main"]["invested"]) > .45
    for s in res["splits"]:
        assert np.allclose(s["safe"], .5 * np.array(s["main"]) + .125) and min(s["safe"]) >= .125


def test_a_running_round_keeps_its_own_settings(tmp_path, kraken):
    step(tmp_path, kraken, 740, "--config", str(CONFIGS / "v0_1.yaml"))
    f = tmp_path / "round_1" / "round.json"
    f.write_text(json.dumps({k: v for k, v in json.loads(f.read_text()).items() if k != "config"}))
    code, d = step(tmp_path, kraken, 760)           # as rounds begun before version 0.2 look
    assert code == 0 and len(d["rows"]) == len(OLD["versions"]) == 13
    step(tmp_path, kraken, 760, "--new-round")
    two = json.loads((tmp_path / "round_2" / "round.json").read_text())
    assert two["config"] == "v0_2.yaml" and json.loads((tmp_path / "round_2" / "summary.json").read_text())["days_done"] == -1
    assert (tmp_path / "round_1" / "summary.json").exists()


def test_stop_limit_sells_everything_and_stays_out():
    bars, days = market(420, drift=.004)
    cfg = copy.deepcopy(CFG)
    cfg["risk"]["halt_at_drawdown"], cfg["risk"]["halve_at_drawdown"] = .02, .01
    b = run(bars, days, cfg, 300)["book"]["trend"]
    first = next(i for i, n in enumerate(b["note"]) if n.startswith("HALT"))
    assert all(n.startswith("HALT") for n in b["note"][first:])
    assert max(b["invested"][first + 2:]) == 0


def test_exact_split_matches_random_sampling():
    for cls in (DiscountedTS, NoiseAwareTS):
        p, g = cls((4,), draws=200000), np.random.default_rng(1)
        for _ in range(60):
            p.update(g.normal([.2, 0, .1, -.1], [1, .8, .6, .25]))
        assert np.allclose(p.exact_weights(), p.weights(), atol=.006)


def test_noise_aware_drops_a_reliable_small_loser_sooner():
    a, b, g = DiscountedTS((4,)), NoiseAwareTS((4,)), np.random.default_rng(2)
    for _ in range(80):
        r = g.normal([0, 0, 0, -.06], [.8, .8, .8, .2])
        a.update(r), b.update(r)
    assert b.exact_weights()[3] < a.exact_weights()[3]


@pytest.fixture
def kraken():
    """Imitates Kraken's public price list, including the unfinished last day."""
    bars, days = market(900, seed=8)
    state = {"today": 0}

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            b = bars[0 if "XBT" in self.path else 1]
            end = state["today"] - D0
            rows = [[int(days[i]) * 86400, *(str(b[k][i]) for k in ("open", "high", "low", "close")),
                     "0", "1.0", 50] for i in range(max(0, end - 720), end + 1)]
            rows[-1][4] = "1"                       # today's close is not final and must be ignored
            body = json.dumps({"error": [], "result": {"PAIR": rows, "last": 0}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield state, f"http://127.0.0.1:{s.server_port}/?pair="
    s.shutdown()


def step(tmp, kraken, day, *extra):
    state, api = kraken
    state["today"] = D0 + day
    code = practice.main(["--yes", "--no-open", "--home", str(tmp), "--api", api,
                          "--today", str(D0 + day), *extra])
    f = tmp / "round_1" / "summary.json"
    return code, json.loads(f.read_text()) if f.exists() else None


def test_practice_round_from_start_to_finish(tmp_path, kraken):
    code, d = step(tmp_path, kraken, 740)
    assert code == 0 and d["days_done"] == -1 and "starts at" in (tmp_path / "tracker.html").read_text(encoding="utf-8")
    code, d = step(tmp_path, kraken, 741)
    assert d["days_done"] == 0 and len(d["dates"]) == 1
    _, skipped = step(tmp_path, kraken, 800)        # two months without running it
    assert skipped["days_done"] == 59 and skipped["checks"]["changed"] == 0
    _, d = step(tmp_path, kraken, 830)
    assert d["checks"] == {**d["checks"], "changed": 0, "revised": 0, "missing_days": 0, "up_to_date": True}
    assert d["series"]["main"][:59] == skipped["series"]["main"][:59]
    assert len(d["rows"]) == len(CFG["versions"]) and all(len(s) == len(d["dates"]) for s in d["series"].values())
    assert {r["verdict"] for r in d["rows"] if r["kind"] == "bandit"} <= {"unclear", "ahead", "behind"}


def test_scheduled_run_never_starts_a_round_but_updates_one(tmp_path, kraken, capsys):
    assert step(tmp_path, kraken, 740, "--auto")[0] == 1 and not (tmp_path / "round_1").exists()
    assert "No practice round" in capsys.readouterr().out
    step(tmp_path, kraken, 740)
    assert step(tmp_path, kraken, 760, "--auto")[1]["days_done"] == 19


def test_changing_settings_mid_round_is_refused(tmp_path, kraken, capsys):
    step(tmp_path, kraken, 740)
    changed = tmp_path / "other.yaml"
    changed.write_text(yaml.safe_dump({**CFG, "status": "edited"}))
    assert step(tmp_path, kraken, 745, "--config", str(changed))[0] == 1
    assert "settings file has changed" in capsys.readouterr().out


def test_no_internet_gives_a_plain_message(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(practice.time, "sleep", lambda s: None)
    assert practice.main(["--yes", "--no-open", "--home", str(tmp_path), "--api", "http://127.0.0.1:9/"]) == 1
    assert "Could not get prices" in capsys.readouterr().out and not (tmp_path / "round_1").exists()
