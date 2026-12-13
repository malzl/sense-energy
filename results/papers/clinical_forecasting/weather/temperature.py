"""Exploratory temperature groups in the day-ahead test. Writes aggregate results only.

Run with .venv/bin/python -B results/papers/clinical_forecasting/weather/temperature.py.
The arrays come from the frozen v2 panel, not the retrospective confirmation year.
"""

import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[2] / "experiments" / "hospital_forecast_v2"
sys.path.insert(0, str(OUT.parents[3] / "code/scripts/hospital_forecast_v2"))
from score import crps13  # noqa: E402

FAMILIES = {"calendar": "flag", "typical": "tempclim", "issued": "temp"}
N, SEED = 3999, 413
DAY = np.arange(48)
TEST_START = pd.Timestamp("2025-06-01")


def write(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, float_format="%.9g")


class Study:
    def __init__(self):
        a = dict(np.load(DATA / "panel.npz"))
        c = pd.read_parquet(DATA / "cases/d01.parquet")
        c = c[c.split.eq("test") & c.eligible].reset_index(drop=True)
        r = pd.read_csv(DATA / "roster.csv").sort_values("j")
        self.trust = pd.factorize(r.trust, sort=True)[0]
        self.scale = r.scale_kwh.to_numpy()
        self.days = pd.DatetimeIndex(a["day"][::48])
        self.holiday = a["holiday"][::48].astype(bool)
        clock = a["clock_change"][::48].astype(bool)
        assert np.all(np.diff(self.days.asi8) == 86_400_000_000_000)
        self.ref = (self.days >= "2023-06-01") & (self.days < TEST_START) & ~clock
        self.test = (self.days >= TEST_START) & ~clock
        assert (self.ref.sum(), self.test.sum()) == (727, 340)
        self.y = a["y"].reshape(-1, 48, len(r)).transpose(0, 2, 1).astype(float)
        self.j = j = c.j.to_numpy()
        self.d = d = c["first"].to_numpy() // 48
        assert (self.days[d] == c.day).all() and (clock[d] == c.clock_change).all()
        assert not c.duplicated(["day", "j"]).any()
        self.nsites = len(r)
        self.n = n = np.isfinite(self.y[d, j]).sum(1) * self.test[d]
        self.full = np.zeros(self.y.shape[:2], dtype=bool)
        self.full[d, j] = n == 48
        assert ((n > 0).sum(), self.full.sum(), n.sum()) == (25206, 23467, 1199016)

        for variant, name in (("", "temperature"), ("clim_", "typical")):
            with np.load(DATA / "inputs" / f"temperature_{variant}test_d01.npz") as f:
                assert np.array_equal(f["day"], c.day) and np.array_equal(f["j"], j)
                path = f["past"].reshape(-1, 48, len(r))
                assert np.isfinite(path).all()
                np.testing.assert_allclose(f["future"][:, -48:], path[d, :, j], atol=2e-5)
                setattr(self, name, path.mean(1, dtype=float))
                if not variant:
                    assert f["complete"].all()
                    np.testing.assert_allclose(self.temperature[d, j], f["issued_mean"], atol=2e-5)

        y = self.y[d, j]
        self.total = {"import": 100 * np.nansum(y, axis=1) / self.scale[j]}
        scored = np.isfinite(y) & self.test[d, None]
        self.overall = []
        for label, suffix in FAMILIES.items():
            q = np.load(DATA / "forecasts/d01" / f"large_c32768_{suffix}.npy", mmap_mode="r")
            assert q.shape == (*y.shape, 13) and np.isfinite(q).all()
            assert (q[:, :, 1:] >= q[:, :, :-1]).all()
            crps = np.zeros_like(y)
            crps[scored] = crps13(y[scored], q[scored])
            assert np.isfinite(crps).all() and (crps >= 0).all()
            self.total[label] = 100 * crps.sum(1) / self.scale[j]
            means = np.array([crps[scored & (j[:, None] == s)].mean() for s in range(self.nsites)])
            self.overall.append((100 * means / self.scale).mean())
        for earlier in ("calendar", "typical"):
            self.total["issued_minus_" + earlier] = self.total["issued"] - self.total[earlier]
        self.blocks = ((c.day - TEST_START).dt.days // 14).to_numpy()
        self.nb = self.blocks.max() + 1
        assert self.nb == 25
        self.weights = np.random.default_rng(SEED).exponential(size=(N, self.nb))
        self.ordinary = np.random.default_rng(SEED).multinomial(
            self.nb, np.full(self.nb, 1 / self.nb), N
        )
        self.summary, self.thresholds, self.spells = [], [], []

    def classify(self, criterion):
        measure = self.temperature
        if criterion == "anomaly":
            measure = measure - self.typical
        lower, upper = np.quantile(measure[self.ref], [0.1, 0.9], axis=0)
        for group, cut in (("cold", lower), ("hot", upper)):
            self.thresholds.append(
                dict(
                    criterion=criterion,
                    group=group,
                    reference_days=self.ref.sum(),
                    min_c=cut.min(),
                    median_c=np.median(cut),
                    max_c=cut.max(),
                )
            )
        # No cut is determined by the test year, the site roster's availability on a day,
        # or observed import. The two test clock-change dates break any streak.
        self.cold = (measure < lower) & self.test[:, None]
        self.hot = (measure > upper) & self.test[:, None]
        self.middle = ~(self.cold | self.hot) & self.test[:, None]

    def runs(self, criterion, group, mask):
        inside = np.zeros_like(mask)
        third = np.zeros_like(mask)
        run_no = np.zeros_like(mask, dtype=int)
        lengths = []
        by_site = np.zeros(self.nsites, dtype=int)
        for site, sequence in enumerate(mask.T):
            edges = np.flatnonzero(np.diff(np.r_[False, sequence, False]))
            for start, end in edges.reshape(-1, 2):
                if end - start >= 3:
                    lengths.append(end - start)
                    by_site[site] += 1
                    inside[start:end, site] = True
                    third[start + 2 : end, site] = True
                    run_no[start:end, site] = len(lengths)
        assert (third == (mask & np.roll(mask, 1, axis=0) & np.roll(mask, 2, axis=0))).all()
        ids = run_no[self.d, self.j][self.n > 0]
        self.spells.append(
            dict(
                criterion=criterion,
                group=group,
                site_runs=len(lengths),
                sites_with_runs=(by_site > 0).sum(),
                median_runs_per_site=np.median(by_site),
                max_length=max(lengths),
                median_length=np.median(lengths),
                run_dates_any_site=inside.any(1).sum(),
                run_dates_majority=(inside.sum(1) > self.nsites / 2).sum(),
                run_site_days=inside.sum(),
                runs_with_scores=np.unique(ids[ids > 0]).size,
                runs_with_three_scores=(np.bincount(ids)[1:] >= 3).sum(),
            )
        )
        return inside, third

    def report(self, criterion, group, keep):
        m = keep[self.d, self.j] & (self.n > 0)
        cell = self.blocks[m] * self.nsites + self.j[m]

        def tab(v):
            return np.bincount(cell, weights=v[m], minlength=self.nsites * self.nb).reshape(
                self.nb, self.nsites
            )

        full = tab(self.n)
        used = full.sum(0) > 0
        den = full[:, used]
        bden, oden = self.weights @ den, self.ordinary @ den
        ok = (oden > 0).all(1)
        dates = np.bincount(self.d[m])
        base = dict(
            criterion=criterion,
            group=group,
            sites=used.sum(),
            site_days=m.sum(),
            dates=(dates > 0).sum(),
            slots=den.sum(),
            blocks=(den.sum(1) > 0).sum(),
            max_block_share=den.sum(1).max() / den.sum(),
            mean_issued_c=self.temperature[self.d[m], self.j[m]].mean(),
            ordinary_valid_draws=ok.sum(),
        )
        largest = int(np.argmax(den.sum(1)))
        keep_site = den.sum(0) > den[largest]
        base.update(sites_after_removing_largest=keep_site.sum())
        draws = {}
        for metric, totals in self.total.items():
            top = tab(totals)[:, used]
            sites = top.sum(0) / den.sum(0)
            boot = ((self.weights @ top) / bden).mean(1)
            draws[metric] = boot
            lo, hi = np.quantile(boot, [0.025, 0.975])
            oll, ohu = np.quantile(((self.ordinary[ok] @ top) / oden[ok]).mean(1), [0.025, 0.975])
            trim = (
                (top.sum(0) - top[largest])[keep_site] / (den.sum(0) - den[largest])[keep_site]
            ).mean()
            self.summary.append(
                dict(
                    **base,
                    metric=metric,
                    estimate=sites.mean(),
                    lo=lo,
                    hi=hi,
                    same_sites=sites[keep_site].mean(),
                    remove_largest=trim,
                    ordinary_lo=oll,
                    ordinary_hi=ohu,
                    sites_negative=(sites < 0).sum(),
                )
            )
        return draws

    def summarize(self):
        interactions = []
        for criterion in ("temperature", "anomaly"):
            self.classify(criterion)
            mid = self.report(criterion, "middle", self.middle)
            if criterion == "temperature":
                self.report(criterion, "all", self.middle | self.cold | self.hot)
            for name, mask in (("cold", self.cold), ("hot", self.hot)):
                spell, third = self.runs(criterion, name, mask)
                tail = self.report(criterion, name, mask)
                for metric in ("issued_minus_calendar", "issued_minus_typical"):
                    route = [
                        r
                        for r in self.summary
                        if r["criterion"] == criterion and r["metric"] == metric
                    ]
                    lookup = {r["group"]: r["estimate"] for r in route}
                    low, high = np.quantile(tail[metric] - mid[metric], [0.025, 0.975])
                    interactions.append(
                        dict(
                            criterion=criterion,
                            group=name,
                            metric=metric,
                            tail_minus_middle=lookup[name] - lookup["middle"],
                            lo=low,
                            hi=high,
                        )
                    )
                self.report(criterion, name + "_spell", spell)
                self.report(criterion, name + "_third_plus", third)
                if criterion == "temperature":
                    self.report(criterion, name + "_short", mask & ~spell)
        tab = pd.DataFrame(self.summary)
        all_cases = tab[(tab.criterion == "temperature") & (tab.group == "all")].set_index("metric")
        np.testing.assert_allclose(
            all_cases.loc[list(FAMILIES), "estimate"],
            self.overall,
            atol=1e-6,
        )
        write("thresholds", self.thresholds)
        write("spells", self.spells)
        write("scores", self.summary)
        write("interactions", interactions)
        print(tab[(tab.metric == "issued_minus_typical")].round(3).to_string(index=False))

    def matched(self):
        """Half-hour changes vs linear interpolation between calendar-matched control days.

        Each forecast tail uses its own eligible targets, then at most one date either side.
        Reuse of controls within site is permitted. For the descriptive interval we resample
        the whole trust with all its sites and dates held together, conditional on test dates.
        """
        # Use the absolute-temperature classification for descriptive import profiles.
        valid = self.full & ~self.holiday[:, None]
        rows, metrics = [], []
        for name, exposed in (("cold", self.cold), ("hot", self.hot)):
            d, j = np.nonzero(exposed & valid)
            middle = self.middle & valid
            for window in (14, 28, 42):
                offset = np.arange(7, window + 1, 7)
                prev = d[:, None] - offset
                after = d[:, None] + offset
                prev = np.max(np.where(middle[prev, j[:, None]], prev, -1), axis=1)
                after = np.min(
                    np.where(
                        (after < len(self.days))
                        & middle[after.clip(max=len(self.days) - 1), j[:, None]],
                        after,
                        len(self.days),
                    ),
                    axis=1,
                )
                use = (prev >= 0) & (after < len(self.days))
                left, right, s, target = prev[use], after[use], j[use], d[use]
                assert (left < target).all() and (right > target).all()
                assert np.all(self.days[left].weekday == self.days[target].weekday)
                assert np.all(self.days[right].weekday == self.days[target].weekday)
                assert np.all(middle[left, s] & middle[right, s])
                w = ((right - target) / (right - left))[:, None]
                base = w * self.y[left, s] + (1 - w) * self.y[right, s]
                diff = self.y[target, s] - base
                sites = np.unique(s)
                count = np.bincount(s, minlength=self.nsites)[sites]

                def site_average(x, s=s, sites=sites):
                    return np.stack([x[s == site].mean(0) for site in sites])

                average = site_average(diff)
                pct = 100 * average / self.scale[sites, None]
                ratio = 100 * average.sum(1) / site_average(base).sum(1)
                assert np.isfinite(ratio).all()
                base_row = dict(
                    group=name,
                    window=window,
                    sites=len(sites),
                    trusts=len(np.unique(self.trust[sites])),
                    candidate_days=len(d),
                    matched_days=len(target),
                    dates=len(np.unique(target)),
                    median_matches_per_site=np.median(count),
                    slots=48 * len(target),
                )
                if window == 28:
                    q = np.quantile(pct, [0.25, 0.5, 0.75], axis=0)
                    for slot in DAY:
                        rows.append(
                            dict(
                                **base_row,
                                slot=slot,
                                start=f"{slot // 2:02d}:{30 * (slot % 2):02d}",
                                q25=q[0, slot],
                                median=q[1, slot],
                                q75=q[2, slot],
                                mean=pct[:, slot].mean(),
                            )
                        )
                features = dict(
                    percent_of_matched_daily_kwh=ratio,
                    daily_kwh=average.sum(1),
                    pct_of_estimation_mean=pct.mean(1),
                    morning_pct_of_estimation_mean=pct[:, 16:24].mean(1),
                    afternoon_pct_of_estimation_mean=pct[:, 28:36].mean(1),
                    night_pct_of_estimation_mean=pct[:, :10].mean(1),
                )
                values = np.stack(list(features.values()), 1)
                groups = [
                    np.flatnonzero(self.trust[sites] == t) for t in np.unique(self.trust[sites])
                ]
                nt = len(groups)
                draw = np.random.default_rng(SEED).integers(nt, size=(N, nt))
                boot = np.stack(
                    [
                        np.median(values[np.concatenate([groups[t] for t in order])], axis=0)
                        for order in draw
                    ]
                )
                for i, (metric, v) in enumerate(features.items()):
                    q = np.quantile(v, [0.25, 0.5, 0.75])
                    lo, hi = np.quantile(boot[:, i], [0.025, 0.975])
                    metrics.append(
                        dict(
                            **base_row,
                            metric=metric,
                            positive=(v > 0).sum(),
                            mean=v.mean(),
                            q25=q[0],
                            median=q[1],
                            q75=q[2],
                            lo=lo,
                            hi=hi,
                        )
                    )
        write("matched", metrics)
        write("profiles", rows)
        t = pd.DataFrame(metrics)
        print(t[t.metric == "percent_of_matched_daily_kwh"].round(3).to_string(index=False))


if __name__ == "__main__":
    study = Study()
    # Compute import profiles before summarize() changes the active criterion.
    study.classify("temperature")
    study.matched()
    study.thresholds.clear()
    study.summarize()
