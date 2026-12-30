"""Runs every version side by side on the same prices, costs and dates.

One day is: fill yesterday's orders at the open, value at the close, then decide.
The same code serves practice rounds and backtests.
"""
import datetime as dt
import numpy as np
from .arms import NAMES, targets
from .bandit import DiscountedTS, FixedShare, NoiseAwareTS, rebalance
from .reward import arm_reward
from .risk import net_target

LABEL = {"momentum": "Momentum", "trend": "Trend", "breakout": "Breakout",
         "mean_reversion": "Mean reversion"}


class Account:
    """Cash plus coins. Orders are target shares of the account's value."""
    def __init__(self, money, n):
        self.cash, self.units = float(money), np.zeros(n)
        self.fees, self.trades = 0.0, []

    def value(self, price):
        return self.cash + float(self.units @ price)

    def share(self, price):
        return self.units * price / self.value(price)

    def fill(self, order, price, cost, day, why):
        """order: target share per coin, nan where nothing should be traded."""
        total = self.value(price)
        amount = np.where(np.isnan(order), 0.0, order * total - self.units * price)
        for j in sorted(range(len(amount)), key=lambda j: amount[j]):      # sells first
            a = amount[j]
            if order[j] == 0:
                a = -self.units[j] * price[j]
            if a > 0:
                a = min(a, self.cash / (1 + cost))                         # never overdrawn
            if abs(a) < 1e-9:
                continue
            fee = abs(a) * cost
            self.units[j] = 0.0 if order[j] == 0 else self.units[j] + a / price[j]
            self.cash -= a + fee
            self.fees += fee
            self.trades.append({"day": int(day), "coin": j, "amount": float(a),
                                "fee": float(fee), "why": why[j]})


def build(cfg):
    """The selectors under test, by version key."""
    out = {}
    for v in cfg["versions"]:
        if v["kind"] == "bandit":
            kind = NoiseAwareTS if v.get("noise_aware") else DiscountedTS
            out[v["key"]] = kind((len(NAMES),), gamma=0.5 ** (1 / v["half_life_weeks"]),
                                 kappa=cfg["selector"]["prior_weeks"])
        elif v["kind"] == "fixed_share":
            out[v["key"]] = FixedShare(len(NAMES))
    return out


def stop_fill(level, low, slip):
    """Price obtained by a resting stop order. The further the day fell past the stop, the
    worse the fill, because a fast fall leaves few buyers."""
    return level * (1 - slip["base"] - slip["share_of_extra_fall"] * max(0.0, 1 - low / level))


def run(bars, days, cfg, start, money=None, forming=None):
    """start: index of the first day on which versions may trade (at its open).
    forming: opening prices of the day in progress, to show orders filled today."""
    T, n, k = len(days), len(bars), len(NAMES)
    P = {f: np.column_stack([b[f] for b in bars]) for f in ("open", "low", "close", "ok")}
    sig, size = targets(bars, days, cfg)
    money = money or cfg["practice"]["start_money"]
    cost = cfg["costs"]["taker_fee"] + cfg["costs"]["spread_and_slippage"]
    risk, sel = cfg["risk"], cfg["selector"]
    limits = {"asset_cap": risk["max_per_coin"], "halve": risk["halve_at_drawdown"],
              "halt": risk["halt_at_drawdown"]}
    pickers = build(cfg)
    weights = {key: None for key in pickers}
    for v in cfg["versions"]:
        if v["kind"] == "single":
            weights[v["key"]] = np.eye(k)[NAMES.index(v["arm"])]
        elif v["kind"] == "equal":
            use = np.array([name in v.get("arms", NAMES) for name in NAMES], float)
            weights[v["key"]] = use / use.sum()
    arms = [Account(1.0, n) for _ in NAMES]             # what the bandits learn from
    arm_order, arm_path = [None] * k, [[1.0] for _ in NAMES]
    arm_peak = np.ones(k)
    acc = {v["key"]: Account(money, n) for v in cfg["versions"]}
    book = {v["key"]: {"value": [], "note": [], "invested": [], "peak": money, "order": None,
                       "why": None, "halted": False} for v in cfg["versions"]}
    history, rewards_seen = [], []
    trust = {v["key"]: v.get("trust", 1.0) for v in cfg["versions"]}
    blocked = {key: np.full(n, -1) for key in acc}

    def split_of(key):
        """What the selector says, pulled towards an equal split if trust is below 1."""
        return trust[key] * pickers[key].exact_weights() + (1 - trust[key]) / k

    seen = {**{i: np.zeros((k, n)) for i in range(k)}, **{key: np.zeros((k, n)) for key in acc}}

    def smallest(t, key, w):
        """A strategy switching on or off is always acted on. Pure resizing must be larger."""
        flipped = ((sig[t] != seen[key]) & (w[:, None] > 0.01)).any(0)
        return np.where(flipped, risk["min_signal_trade"], risk["min_resize"])

    def reasons(t, key, moved, note):
        if note != "ok":
            return [note.split(":")[1].strip().capitalize()] * n
        if t < start:
            return ["Opening position"] * n
        out = []
        for j in range(n):
            flips = [f"{LABEL[a]} {'on' if sig[t, i, j] else 'off'}" for i, a in enumerate(NAMES)
                     if sig[t, i, j] != sig[t - 1, i, j]
                     and (weights.get(key) is not None and weights[key][i] > 0.01)]
            out.append(", ".join(flips) or ("Monday reshuffle" if moved else "Resized for volatility"))
        return out

    for t in range(200, T + (forming is not None)):
        last = t == T                                   # only today's open is known
        day = days[t] if not last else days[-1] + 1
        ok = bool(P["ok"][t].all()) if not last else True
        op = P["open"][t] if not last else np.asarray(forming, float)
        cl = P["close"][t] if not last else op
        for i, a in enumerate(arms):
            if ok and arm_order[i] is not None and not last:
                a.fill(arm_order[i], op, cost, day, [""] * n)
            if not last:
                arm_path[i].append(a.value(cl))
        for v in cfg["versions"]:
            b, a = book[v["key"]], acc[v["key"]]
            if t < start:
                continue
            if ok and b["order"] is not None:
                a.fill(b["order"], op, cost, day, b["why"])
                b["order"] = None
            if v.get("stop") and ok and not last:       # stop orders resting at the exchange
                level, low = op * (1 - v["stop"]), P["low"][t]
                for j in np.flatnonzero((a.units > 0) & (low <= level)):
                    order, px = np.full(n, np.nan), op.copy()
                    order[j], px[j] = 0.0, stop_fill(level[j], low[j], cfg["costs"]["stop_slippage"])
                    a.fill(order, px, cost, day, ["Stop order hit"] * n)
                    blocked[v["key"]][j] = t
            x = a.value(cl)
            b["value"].append(x)
            b["peak"] = max(b["peak"], x)
            b["invested"].append(float(a.share(cl).sum()))
        if last:
            break

        moved = {key: False for key in acc}
        decided = dt.date.fromordinal(719163 + int(day)).weekday() == 6     # Sunday's close
        if decided:                                     # Monday 00:00 UTC
            if len(arm_path[0]) > 7:
                r = np.array([arm_reward(p, sigma_week=cfg["reward"]["vol_target"] / np.sqrt(52),
                                         phi=cfg["reward"]["drawdown_charge"], peak=arm_peak[i])
                              for i, p in enumerate(arm_path)])
                rewards_seen.append(r)
                for s in pickers.values():
                    s.update(r)
            arm_peak = np.maximum(arm_peak, [max(p) for p in arm_path])
            arm_path = [[p[-1]] for p in arm_path]
        for key, s in pickers.items():
            if weights[key] is None:
                weights[key] = split_of(key)
            elif decided:
                new = rebalance(weights[key], split_of(key), sel["trading_band"], sel["step"])
                moved[key] = not np.allclose(new, weights[key])
                weights[key] = new
        if t >= start - 1 and (decided or t == start - 1):
            history.append({"day": int(day) + 1, **{key: weights[key].tolist() for key in pickers}})

        for i, a in enumerate(arms):                    # learning accounts: no safety limits
            tgt, _ = net_target(np.eye(k)[i], sig[t] * size[t], 0.0, not ok, a.share(cl),
                                min_trade=smallest(t, i, np.eye(k)[i]), **limits)
            if ok:
                seen[i] = sig[t]
            arm_order[i] = np.where(tgt == a.share(cl), np.nan, tgt)
        for v in cfg["versions"]:
            if t < start - 1:
                continue
            key, b, a = v["key"], book[v["key"]], acc[v["key"]]
            cur, note = a.share(cl), "ok"
            if v["kind"] == "cash":
                tgt = cur
            elif v["kind"] == "hold":
                tgt = np.full(n, 1 / n) if t == start - 1 else cur
            elif v["kind"] == "hold_same_risk":
                tgt = size[t].copy() if ok else cur
                tgt = np.where(np.abs(tgt - cur) < risk["min_resize"], cur, tgt)
            else:
                x = a.value(cl)
                dd = 1 - x / b["peak"]
                b["halted"] = b["halted"] or dd >= limits["halt"]
                want = weights[key] @ (sig[t] * size[t])
                fit = min(1.0, v["cap"] / want.sum()) if v.get("cap") and want.sum() > 0 else 1.0
                least = smallest(t, key, weights[key])
                if v.get("cap") and cur.sum() > 1.05 * v["cap"]:
                    least = np.full(n, risk["min_signal_trade"])      # rising prices broke the cap
                tgt, note = net_target(weights[key] * fit, sig[t] * size[t],
                                       1.0 if b["halted"] else dd, not ok, cur,
                                       min_trade=least, **limits)
                if ok:
                    seen[key] = sig[t].copy()
                hit = blocked[key] == t                 # stay out of a stopped coin for a day
                if hit.any():
                    tgt = np.where(hit, cur, tgt)
                    seen[key][:, hit] = 0
                if len(b["value"]) > 1 and x / b["value"][-2] - 1 <= -risk["daily_loss_pause"]:
                    tgt, note = np.minimum(tgt, cur), "PAUSE: daily loss limit" if note == "ok" else note
            order = np.where(tgt == cur, np.nan, tgt)
            b["note"].append(note)
            b["order"] = None if np.isnan(order).all() else order
            b["why"] = reasons(t, key, moved[key], note)
    first = days[start] if start < T else days[-1] + 1
    return {"first_day": int(first), "accounts": acc, "book": book, "splits": history,
            "rewards": np.array(rewards_seen), "signals": sig, "sizes": size}
