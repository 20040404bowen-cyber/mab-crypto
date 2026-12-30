"""The downloader is tested against a small local server that imitates Kraken's."""
import http.server, io, json, threading, zipfile
import pytest
from cbandit import data

DAY = 86400


def rows(first, n, skip=(), trades=500):
    return "".join(f"{(first + i) * DAY},100,110,90,105,1.5,{trades}\n"
                   for i in range(n) if i not in skip)


def archive(names=("XBTGBP", "ETHGBP", "XBTUSD", "ETHUSD")):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("MANIFEST.json", "{}")
        for i, n in enumerate(names):
            z.writestr(f"{n}_1440.csv", rows(17000 + i, 900))
            z.writestr(f"{n}_60.csv", "wrong interval\n" * 3000)
        z.writestr("XBTGBPX_1440.csv", "lookalike pair\n")
    return buf.getvalue()


@pytest.fixture
def serve():
    servers = []

    def start(blob, parts=5, ranges=True):
        size = -(-len(blob) // parts)
        chunks = [blob[i * size:(i + 1) * size] for i in range(parts)]

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                body = chunks[int(self.path[-1])]
                rng = self.headers.get("Range")
                if ranges and rng:
                    a, b = rng.split("=")[1].split("-")
                    a, b = int(a), min(int(b), len(body) - 1)
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {a}-{b}/{len(body)}")
                    body = body[a:b + 1]
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except ConnectionError:
                    pass
        s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        servers.append(s)
        return [f"http://127.0.0.1:{s.server_port}/p{i}" for i in range(parts)]
    yield start
    for s in servers:
        s.shutdown()


def go(tmp_path, *extra):
    return data.main(["--out", str(tmp_path), *extra])


def test_fetches_the_four_daily_files_across_parts(tmp_path, serve):
    assert go(tmp_path, "--urls", *serve(archive())) == 0
    for i, k in enumerate(data.WANTED):
        assert (tmp_path / f"{k}_1440.csv").read_text().replace("\r\n", "\n") == rows(17000 + i, 900)


def test_stops_if_the_server_would_send_everything(tmp_path, serve, capsys):
    assert go(tmp_path, "--urls", *serve(archive(), ranges=False)) == 1
    assert "STOPPED" in capsys.readouterr().out
    assert not list(tmp_path.glob("*.csv"))


def test_damaged_archive_leaves_no_price_file(tmp_path, serve):
    blob = bytearray(archive())
    i = blob.find(b"XBTGBP_1440.csv") + 40
    blob[i:i + 20] = bytes(20)
    assert go(tmp_path, "--urls", *serve(bytes(blob))) == 1
    assert not list(tmp_path.glob("BTCGBP*"))


def test_unknown_names_save_the_file_list(tmp_path, serve):
    assert go(tmp_path, "--urls", *serve(archive(("FOOGBP",)))) == 1
    assert "FOOGBP_1440.csv" in (tmp_path / "archive_contents.txt").read_text()


def test_missing_pair_is_reported(tmp_path, serve, capsys):
    assert go(tmp_path, "--urls", *serve(archive(("XBTGBP", "XBTUSD", "ETHUSD")))) == 0
    out = capsys.readouterr().out
    assert "Not in the archive: ETHGBP" in out and "GBP pairs: incomplete" in out


def test_local_zip(tmp_path):
    z = tmp_path / "full.zip"
    z.write_bytes(archive())
    assert go(tmp_path / "out", "--zip", str(z)) == 0


def test_coverage_finds_gaps_bad_rows_and_start(tmp_path):
    p = tmp_path / "BTCGBP_1440.csv"
    text = rows(17000, 100, skip=range(20, 80)) + rows(17100, 900)
    p.write_text(text + f"{18000 * DAY},100,90,110,105,1,5\n" + f"{17500 * DAY},100,110,90,105,1.5,500\n")
    r = data.coverage(p)
    assert r["missing_days"] == 60 and r["bad_rows"] == 1 and r["duplicate_rows"] == 1
    # the 60-day gap is too large for the 99% rule, so the usable history starts after it
    assert r["usable_from_99pct"] == "2016-10-06"


def test_report_contains_no_prices(tmp_path, serve):
    go(tmp_path, "--urls", *serve(archive()))
    rep = json.loads((tmp_path / "coverage_report.json").read_text())
    assert not {"open", "high", "low", "close", "return"} & set(rep["BTCGBP"])
