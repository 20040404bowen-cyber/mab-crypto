"""Fetch only the daily files we need from Kraken's price archive, then check coverage.

Kraken publishes its full history as one ZIP of about 10 GB, cut into five parts.
A ZIP keeps its index at the end, so this reads the index and then only the bytes of
the chosen files. It uses Python's standard library only: no account, keys or orders.

The report shows coverage (dates, gaps, trades per day) and never prices or returns, so
looking at it cannot influence the rules, which are meant to be frozen first.
"""
import argparse, csv, datetime as dt, hashlib, io, json, re, shutil, statistics, sys
import urllib.error, urllib.request, zipfile, zlib
from pathlib import Path

BASE = "https://assets.kraken.com/marketing/institutions/Kraken_OHLCVT_Full.zip.part"
PARTS = [f"{BASE}{i:02d}" for i in range(5)]
WANTED = {                                # our name -> how the pair may be spelled
    "BTCGBP": r"(XBT|BTC)GBP", "ETHGBP": r"ETHGBP",
    "BTCUSD": r"(XBT|BTC)USD", "ETHUSD": r"ETHUSD"}
DAY = 86400


class RangeError(RuntimeError):
    pass


def _get(url, first, last, timeout=60, tries=4):
    req = urllib.request.Request(url, headers={
        "Range": f"bytes={first}-{last}", "User-Agent": "cbandit-data/0.1"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.status != 206:       # server ignored Range: stop before 2 GB arrives
                    raise RangeError("The server sent the whole file instead of a part of it.")
                total = int(r.headers["Content-Range"].rsplit("/", 1)[1])
                body = r.read()
            if len(body) != min(last, total - 1) - first + 1:
                raise OSError("short read")
            return body, total
        except urllib.error.HTTPError:
            raise
        except (OSError, urllib.error.URLError):
            if attempt == tries - 1:
                raise


class RemoteParts(io.RawIOBase):
    """Read-only view of several web files as if they were joined end to end."""
    def __init__(self, urls):
        self.urls, self.sizes, self.pos, self.fetched = urls, [], 0, 0
        for u in urls:
            self.sizes.append(_get(u, 0, 0)[1])
        self.total = sum(self.sizes)

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.total}[whence] + off
        return self.pos

    def readinto(self, buf):
        want, start = min(len(buf), self.total - self.pos), 0
        if want <= 0:
            return 0
        for url, size in zip(self.urls, self.sizes):
            if self.pos < start + size:   # one part per call; the caller asks again
                a = self.pos - start
                body, _ = _get(url, a, min(a + want, size) - 1)
                buf[:len(body)] = body
                self.pos += len(body)
                self.fetched += len(body)
                return len(body)
            start += size
        return 0


def pick(names):
    """Match archive names such as XBTGBP_1440.csv to the pairs we want."""
    found = {}
    for key, pat in WANTED.items():
        hits = [n for n in names if re.fullmatch(
            pat + "1440", re.sub(r"[^A-Z0-9]", "", Path(n).stem.upper()))
            and n.lower().endswith(".csv")]
        if len(hits) > 1:
            raise RuntimeError(f"More than one archive file matches {key}: {hits}")
        if hits:
            found[key] = hits[0]
    return found


def extract(fileobj, out):
    with zipfile.ZipFile(fileobj) as z:   # zipfile verifies each file's checksum
        names = z.namelist()
        found = pick(names)
        if not found:
            (out / "archive_contents.txt").write_text("\n".join(names), encoding="utf-8")
            raise RuntimeError("None of the four files was found. The archive's file list "
                               "is saved in archive_contents.txt.")
        for key, name in found.items():
            print(f"  {key}: {name}")
            tmp = out / f"{key}_1440.csv.part"
            try:
                with z.open(name) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            except BaseException:
                tmp.unlink(missing_ok=True)   # never leave half a file behind
                raise
            tmp.replace(out / f"{key}_1440.csv")
    return found


def coverage(path):
    """Describe one file without revealing any price."""
    days, trades, bad = [], {}, 0
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            try:
                t = int(float(row[0]))
                o, h, l, c, v = map(float, row[1:6])
                n = int(float(row[6]))
                ok = 0 < l <= min(o, c) and h >= max(o, c) and v >= 0 and t % DAY == 0
            except (ValueError, IndexError):
                ok = False
            if not ok:
                bad += 1
                continue
            days.append(t // DAY)
            trades[t // DAY] = n
    if not days:
        raise RuntimeError(f"{path.name} has no usable rows")
    uniq = sorted(set(days))
    last = uniq[-1]
    start = None                          # earliest day with 99% of later days present
    for i, d in enumerate(uniq):
        if (len(uniq) - i) / (last - d + 1) >= 0.99:
            start = d
            break
    d2s = lambda d: (dt.date(1970, 1, 1) + dt.timedelta(days=d)).isoformat()
    used = [trades[d] for d in uniq if d >= start]
    gap = max((b - a - 1 for a, b in zip(uniq, uniq[1:]) if a >= start), default=0)
    return {"first_day": d2s(uniq[0]), "last_day": d2s(last), "days": len(uniq),
            "missing_days": last - uniq[0] + 1 - len(uniq),
            "duplicate_rows": len(days) - len(uniq), "bad_rows": bad,
            "usable_from_99pct": d2s(start), "longest_gap_after_start": gap,
            "median_trades_per_day_first_year": int(statistics.median(used[:365])),
            "median_trades_per_day_last_year": int(statistics.median(used[-365:])),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def report(out):
    res = {k: coverage(out / f"{k}_1440.csv") for k in WANTED
           if (out / f"{k}_1440.csv").exists()}
    if not res:
        raise RuntimeError("No price files to check yet.")
    lines = ["Coverage report (dates and trade counts only, no prices)", ""]
    for k, r in res.items():
        lines += [k] + [f"  {a.replace('_', ' ')}: {b}" for a, b in r.items()] + [""]
    for cur in ("GBP", "USD"):
        pair = [res.get(c + cur) for c in ("BTC", "ETH")]
        if all(pair):
            s = dt.date.fromisoformat(max(p["usable_from_99pct"] for p in pair))
            e = dt.date.fromisoformat(min(p["last_day"] for p in pair))
            t = s + dt.timedelta(days=200)
            lines.append(f"{cur} pairs: both usable from {s}; testing could start {t} after "
                         f"the 200-day warm-up, giving {max(0, (e - t).days) / 365.25:.1f} years")
        else:
            lines.append(f"{cur} pairs: incomplete, at least one coin is missing")
    text = "\n".join(lines) + "\n"
    (out / "coverage_report.txt").write_text(text, encoding="utf-8")
    (out / "coverage_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n" + text)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "data" / "raw"))
    ap.add_argument("--zip", help="use a copy of the full ZIP that is already on this PC")
    ap.add_argument("--check-only", action="store_true", help="only re-check saved files")
    ap.add_argument("--urls", nargs="+", default=PARTS, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        if not a.check_only:
            if a.zip:
                print("Reading the ZIP on this PC...")
                with open(a.zip, "rb") as f:
                    found = extract(f, out)
            else:
                print("Reading the index of Kraken's archive...")
                remote = RemoteParts(a.urls)
                found = extract(io.BufferedReader(remote, 1 << 20), out)
                print(f"Downloaded {remote.fetched / 1e6:.1f} MB "
                      f"of a {remote.total / 1e9:.1f} GB archive.")
            for k in set(WANTED) - set(found):
                print(f"  Not in the archive: {k}")
        report(out)
    except (RangeError, RuntimeError, OSError, EOFError, zlib.error,
            zipfile.BadZipFile) as e:
        print(f"\nSTOPPED: {e}")
        print("Nothing was traded or changed. See data\\README.md for the manual route.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
