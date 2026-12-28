"""Benchmark panel on the GPU, with the same issue-time inputs as the Chronos runs."""

import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))

from frozen import setup, values  # noqa: E402
from grid import HALF, P  # noqa: E402

HOME = ROOT / "results/experiments/clinical_review/profiles/figure_agent/current/fig3_benchmark"
PRIVATE = HOME / "private"
HOURS = 336
# Input sets match the benchmark: history, then calendar, temperature, irradiance.
SETS = {"history": 0, "calendar": 7, "temperature": 8, "solar": 9}


class Panel:
    def __init__(self, device="cuda"):
        import torch

        a = setup("solar")
        self.a, self.device = a, device
        n = len(a["hist"])
        self.n = n
        size = n + 400  # room for a full forecast week after the last reading
        extra = np.arange(1, 401)
        utc = np.r_[a["slotutc"], a["slotutc"][-1] + extra]
        wall = np.r_[a["wall"], a["wall"][-1] + extra * HALF].astype("datetime64[ns]")
        day = wall.astype("datetime64[D]")
        slot = ((wall - day) / np.timedelta64(30, "m")).astype(int)
        weekday = (day.astype(int) + 3) % 7
        np.testing.assert_array_equal(slot[:n], a["slot"])
        np.testing.assert_array_equal(weekday[:n], a["weekday"])
        year = (day - day.astype("datetime64[Y]")).astype(int)
        np.testing.assert_array_equal(year[:n] + 1, a["year"])
        # The eight days after 8 May 2026 contain no bank holiday.
        holiday = np.r_[a["holiday"], np.zeros(400)]
        cal = [holiday]
        for x, period in [(slot, 48), (weekday, 7), (year, 365.25)]:
            cal += [np.sin(2 * np.pi * x / period), np.cos(2 * np.pi * x / period)]
        assert len(cal[0]) == size

        def put(x, kind="f4"):
            return torch.as_tensor(np.asarray(x, kind), device=device)

        self.scale = put(a["scale"])
        self.hist = put(a["hist"] / a["scale"])
        self.y = put(a["y"] / a["scale"])
        self.clock = put(a["clock"], "i8")
        self.cal = put(np.stack(cal))
        self.utc = put(utc, "i8")
        self.runs = put(a["runs"], "i8")
        self.levels = put(P)
        step = np.diff(np.r_[0, (P[1:] + P[:-1]) / 2, 1])
        self.weight = put(step)
        self.past, self.wx = {}, {}
        for k, (shift, unit) in {"temp": (10, 6), "sun_mean": (0, 200)}.items():
            self.past[k] = put((np.nan_to_num(a["past"][k], nan=shift) - shift) / unit)
            self.wx[k] = put((a["cov"][k] - shift) / unit)

    def external(self, u, j, lookback, inputs):
        """Calendar and weather known at issue u. One forecast run per issue."""
        import torch

        count = SETS[inputs]
        if not count:
            return None
        t = u[:, None] + torch.arange(-lookback, HOURS, device=u.device)
        out = [self.cal[:, t].transpose(0, 1)]
        for k in ["temp", "sun_mean"][: count - 7]:
            run = self.runs[u][:, None]
            step = self.utc[t[:, lookback:]] - 48 * run
            left, right = step // 12, (step + 11) // 12
            x = self.wx[k][run, j[:, None], right]
            if k == "temp":
                c = self.wx[k][run, j[:, None], left]
                x = c + (x - c) * (step % 12) / 12
            before = self.past[k][t[:, :lookback], j[:, None]]
            out.append(torch.cat([before, x], dim=1)[:, None])
        return torch.cat(out, dim=1)

    def window(self, u, j, lookback):
        import torch

        t = u[:, None] + torch.arange(-lookback, 0, device=u.device)
        return self.hist[t, j[:, None]]

    def target(self, u, j, stop):
        """Readings before `stop` on the clock in force at issue. Others are NaN."""
        import torch

        t = u[:, None] + torch.arange(HOURS, device=u.device)
        i = t.clamp(max=self.n - 1)
        ok = (t < stop) & (self.clock[i] == self.clock[u - 1][:, None])
        return torch.where(ok, self.y[i, j[:, None]], torch.nan)


def daily_issues(a, start, stop):
    """16:30 issues for a period, as grid.make chooses them for the test."""
    b = np.arange(start - 15, stop - 47, 48)
    return b[a["clock"][b + 47] == a["clock"][b - 1]]


def check(panel):
    """Inputs equal those supplied to Chronos-3 Large with temperature and irradiance."""
    import torch
    from frozen import inputs

    a = panel.a
    np.testing.assert_array_equal(daily_issues(a, *a["split"][-2:]), a["anchors"])
    for u in [a["split"][0] + 5000, a["anchors"][0], a["anchors"][207], a["anchors"][-1]]:
        x, z, *_ = inputs(a, "solar", int(u))
        assert a["fields"] == ["holiday", "sun_mean", "temp"]
        uu = torch.full((77,), int(u), device=panel.device)
        j = torch.arange(77, device=panel.device)
        e = panel.external(uu, j, 672, "solar").cpu().numpy()
        h = panel.window(uu, j, 672).cpu().numpy()
        np.testing.assert_allclose(h * a["scale"][:, None], x[:, 0, -672:], rtol=1e-5)
        full = np.concatenate([x[:, 1:, -672:], z[:, 1:, :HOURS]], axis=2)
        inside = np.arange(u - 672, u + HOURS) < panel.n
        np.testing.assert_allclose(e[:, 0, inside], full[:, 0, inside], atol=1e-6)
        np.testing.assert_allclose(e[:, 7] * 6 + 10, full[:, 2], atol=2e-4)
        np.testing.assert_allclose(e[:, 8] * 200, full[:, 1], atol=2e-2)
    assert values is not None
    print("Inputs match the Chronos runs at four issue times", flush=True)
