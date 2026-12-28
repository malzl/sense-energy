"""Summers 1950 to 1969 of the 12 climate models for the England box, from the public Amazon copy of NEX-GDDP-CMIP6.

The files hold one global chunk per day. The chunks of June to August are read with a few range requests and only
the box is kept. Needs h5py: /home/malzn/fm-envs/timesfm3/bin/python fetch_nex_early.py [YEAR | winter]
"winter" keeps January, February and December of each year instead (folder nex_early_winter).
"""

import io
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import requests

sys.dont_write_bytecode = True
ROOT = "https://nex-gddp-cmip6.s3.us-west-2.amazonaws.com/"
HOME = Path("/dev/shm/sense-extremes-1018")
WINTER = "winter" in sys.argv
OUT = HOME / ("nex_early_winter" if WINTER else "nex_early")
text = (Path(__file__).parent / "fetch_nex.py").read_text()
MODELS = dict(re.findall(r'"([A-Za-z0-9-]+)": "(r1i1p1f\d)"', text))


class Remote(io.RawIOBase):
    def __init__(self, url, block=8 << 20):
        self.url, self.at, self.block, self.kept, self.session = (
            url,
            0,
            block,
            {},
            requests.Session(),
        )
        self.size = int(self.session.head(url, timeout=30).headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, o, w=0):
        self.at = o if w == 0 else self.at + o if w == 1 else self.size + o
        return self.at

    def tell(self):
        return self.at

    def readinto(self, b):
        n, out = min(len(b), self.size - self.at), bytearray()
        while len(out) < n:
            q = self.at + len(out)
            k = q // self.block
            if k not in self.kept:
                head = {
                    "Range": f"bytes={k * self.block}-{min(self.size, (k + 1) * self.block) - 1}"
                }
                r = self.session.get(self.url, headers=head, timeout=90)
                r.raise_for_status()
                self.kept[k] = r.content
            out += self.kept[k][q - k * self.block :][: n - len(out)]
        b[:n] = out
        self.at += n
        return n


def get(job):
    model, year, field, lat, lon = job
    path = OUT / f"{model}_{year}_{field}.npz"
    if path.exists():
        return True
    run = MODELS[model]
    for attempt in range(4):
        try:
            prefix = f"NEX-GDDP-CMIP6/{model}/historical/{run}/{field}/{field}_day_{model}_historical_{run}_"
            keys = re.findall(
                r"<Key>([^<]+)</Key>",
                requests.get(ROOT, params={"list-type": 2, "prefix": prefix}, timeout=30).text,
            )
            keys = [k for k in keys if f"_{year}" in k.rsplit("/", 1)[1]]
            key = sorted(keys, key=lambda k: "v2.0" in k)[-1]
            with h5py.File(Remote(ROOT + key), "r") as h:
                d = h[field]
                n = len(d)
                edges = (
                    np.arange(0, 361, 30)
                    if n == 360
                    else np.cumsum([0, 31, 28 + (n == 366), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
                )
                use = (1, 2, 12) if WINTER else (6, 7, 8)
                days = np.concatenate([np.arange(edges[m - 1], edges[m]) for m in use])
                i = [int(np.abs(h["lat"][:] - v).argmin()) for v in lat]
                j = [int(np.abs(h["lon"][:] - v % 360).argmin()) for v in lon]
                assert (
                    np.abs(h["lat"][:][i] - lat).max() < 0.05
                    and np.abs(h["lon"][:][j] - lon % 360).max() < 0.05
                )
                x = np.stack([d[k][np.ix_(i, j)] for k in days])
            x = np.where(np.isfinite(x) & (x < 1e3), np.round((x - 273.15) * 100), -32768).astype(
                np.int16
            )
            mon = np.repeat(use, [edges[m] - edges[m - 1] for m in use])
            tmp = path.with_suffix(".part.npz")
            np.savez_compressed(tmp, x=x, mon=mon, key=key)
            tmp.replace(path)
            return True
        except Exception as e:  # retry, then report
            last = repr(e)[:160]
            time.sleep(2**attempt)
    print("FAILED", model, year, field, last, flush=True)
    return False


def main():
    OUT.mkdir(exist_ok=True)
    with np.load(next((HOME / "nex").glob("MIROC6_*_tasmax.npz"))) as z:
        lat, lon = z["lat"].astype(float), z["lon"].astype(float)
    years = [int(v) for v in sys.argv[1:] if v.isdigit()] or range(1950, 1970)
    jobs = [(m, y, f, lat, lon) for y in years for m in MODELS for f in ("tasmax", "tasmin")]
    tic = time.time()
    with ProcessPoolExecutor(16) as pool:
        for k, _ok in enumerate(pool.map(get, jobs), 1):
            if k % 16 == 0 or k == len(jobs):
                print(k, "of", len(jobs), round(time.time() - tic), "s", flush=True)
    print("FINISHED", len(list(OUT.glob("*[0-9]_tas*.npz"))), flush=True)


if __name__ == "__main__":
    main()
