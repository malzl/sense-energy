"""Transfer the released EpICL predictive copula to fixed Chronos-3 Large site quantiles.

Run prepare and score in the study environment and infer in the pinned EpICL
environment. Prepare freezes all 433 trust-day queries before model inference.
Only pre-test residuals enter the EpICL context. Joint queries contain every
site and every half-hour of one target day, with the original measurements
read separately for verification. A discrete rank transfer keeps each of the
64 Chronos marginal values exactly, including ties on the marginal value axis.
"""

import argparse
import hashlib
import json
import os
import zlib
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "results/experiments/hospital_forecast/main"
DEST = STUDY / "epicl/trust_copula"
TRUST = STUDY / "chronos3/large_max_context/trust"
SCOPE = (433, 12, 69)
MEMBERS = 64
MAX_CONTEXT_ROWS = 1024
MAX_DATES = 32
RELEASE = "10322713540cfd327ec73c97e2994d26bb582d6c"
WEIGHT_REVISION = "55c16395cf6a4971bef88a2be5c556aba6a6e21b"
WEIGHTS = {
    "kumo-large.safetensors": "e9ebaf846a7365453069e8ef3b1ba23590fb6f93ed7868c16ba2d624abac1c65",
    "epicl-large/model.safetensors": "6f651bce330f635e8246d85866c96828f80a12762705b497886d70ab0a110e31",
    "epicl-large/config.json": "442f4c4a4c0c8567ceef7adc37d70d360401e90be7f2629c8bdda07ecce338df",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def features(days, slots, site, forecast, scales, n_sites):
    """Calendar and site predictors plus two issue-safe summaries from the same Base model."""
    days = pd.DatetimeIndex(days)
    elapsed = (days - pd.Timestamp("2022-01-01")).days.to_numpy()
    annual = 2 * np.pi * elapsed / 365.25
    week = 2 * np.pi * days.dayofweek.to_numpy() / 7
    clock = 2 * np.pi * slots / 48
    return np.column_stack(
        (
            elapsed / 365.25,
            np.sin(annual),
            np.cos(annual),
            np.sin(week),
            np.cos(week),
            np.sin(clock),
            np.cos(clock),
            forecast[:, 6] / scales,
            (forecast[:, 11] - forecast[:, 1]) / scales,
            np.eye(n_sites)[site],
        )
    ).astype("float32")


def prepare():
    from chronos3_peak import reference
    from chronos3_trust_scenarios import HISTORY
    from copula import error_ranks, pack
    from copula_dates import historical_issues
    from design import DATES
    from horizon_design import LEADS, TZ, at_lead
    from horizon_joint import eligibility

    cases = reference()[["group", "day", "sites"]].copy()
    cases.insert(0, "case", np.arange(len(cases)))
    assert (len(cases), cases.group.nunique(), cases.day.nunique()) == SCOPE
    keys = pd.read_parquet(STUDY / "issues.parquet")
    test = keys.loc[keys.split.eq("test")]
    history = historical_issues(keys)
    with np.load(STUDY / "panel.npz") as a:
        arrays = {key: a[key] for key in ("utc", "y")}
    cutoff = at_lead(test, arrays, max(LEADS)).issue.min()
    hmask = (history.day + pd.Timedelta(days=1)).dt.tz_localize(TZ).le(cutoff).to_numpy()
    hmask &= eligibility(history, arrays)
    tmask = test.scheduled.to_numpy() & eligibility(test, arrays)
    hist = np.load(HISTORY, mmap_mode="r")
    hd, hy, hq = pack(history.loc[hmask], hist[hmask], arrays)
    base = np.load(STUDY / "chronos3/d01/base_c672.npy", mmap_mode="r")
    td, _, tq = pack(test.loc[tmask], base[tmask], arrays)
    local = pd.to_datetime(arrays["utc"], unit="ns", utc=True).tz_convert(TZ).tz_localize(None)
    first, last = DATES["main"][:2]
    scale = np.nanmean(
        arrays["y"][(local.normalize() >= first) & (local.normalize() <= last)],
        axis=0,
        dtype="float64",
    )
    z = error_ranks(hy, hq, scale)
    roster = pd.read_csv(STUDY / "roster.csv")
    groups = roster.groupby("organisation_name").indices
    dest = DEST / "inputs"
    dest.mkdir(exist_ok=True, parents=True)
    outcomes = []
    for tid, (name, c) in enumerate(cases.groupby("group", sort=True)):
        js = groups[name]
        S = len(js)
        assert c.sites.eq(S).all()
        complete = np.flatnonzero(np.isfinite(z[:, :, js]).all(axis=(1, 2)))
        picked = complete[
            np.linspace(0, len(complete) - 1, min(len(complete), MAX_DATES), dtype=int)
        ]
        assert (
            len(picked) >= 8
            and pd.Timestamp(hd[picked[-1]]) + pd.Timedelta(days=1) < cases.day.min()
        )
        count = min(16, MAX_CONTEXT_ROWS // (len(picked) * S))
        assert count >= 2
        h, b, j = np.indices((len(picked), count, S)).reshape(3, -1)
        slots = ((48 * b // count) + h) % 48
        hr, hj = picked[h], js[j]
        xtrain = features(hd[hr], slots, j, hq[hr, slots, hj], scale[hj], S)
        ytrain = z[hr, slots, hj].astype("float32")
        querydays = pd.DatetimeIndex(td).get_indexer(c.day)
        assert min(querydays) >= 0
        qd, s, j = np.indices((len(c), 48, S)).reshape(3, -1)
        qr, qj = querydays[qd], js[j]
        xquery = features(td[qr], s, j, tq[qr, s, qj], scale[qj], S).reshape(
            len(c), 48 * S, xtrain.shape[1]
        )
        assert np.isfinite(xtrain).all() and np.isfinite(ytrain).all() and np.isfinite(xquery).all()
        seeds = np.asarray(
            [zlib.crc32(f"413/{name}/{d.date().isoformat()}".encode()) for d in c.day],
            dtype="int64",
        )
        file = dest / f"t{tid:02d}.npz"
        np.savez(
            file,
            xtrain=xtrain,
            ytrain=ytrain,
            query=xquery,
            cases=c.case.to_numpy(),
            seeds=seeds,
            site_indices=js,
            site_codes=roster.site.iloc[js].to_numpy(dtype=str),
            context_dates=np.asarray(hd[picked], dtype="datetime64[D]"),
            context_row_keys=np.column_stack([hr, slots, hj]),
        )
        cases.loc[c.index, "trust_id"] = tid
        outcomes.append(
            dict(
                trust_id=tid,
                trust=name,
                sites=S,
                cases=len(c),
                context_rows=len(ytrain),
                complete_donor_dates=len(complete),
                context_dates=len(picked),
                slots_per_date=count,
                last_context_date=str(pd.Timestamp(hd[picked[-1]]).date()),
                query_rows=48 * S,
                input_sha256=digest(file),
            )
        )
    cases["trust_id"] = cases.trust_id.astype(int)
    cases.to_csv(DEST / "cases.csv", index=False)
    pd.DataFrame(outcomes).to_csv(DEST / "contexts.csv", index=False)
    scope_hash = digest(DEST / "cases.csv")
    protocol = dict(
        model="EpICL Large, plain single-view, exact kernel, cached conditioning",
        n_estimators=1,
        members=MEMBERS,
        label_noise=True,
        source_commit=RELEASE,
        weights_revision=WEIGHT_REVISION,
        weight_sha256=WEIGHTS,
        cases_sha256=scope_hash,
        context_manifest_sha256=digest(DEST / "contexts.csv"),
        case_selection="All previously verified 433 regular complete measured trust-days, 12 trusts, 69 days",
        features="linear time; sin/cos year, weekday and half-hour; Base c672 median and central 80% width divided by site training mean; site one-hot",
        labels="Normal scores of pre-test Base c672 standardized residuals within site and half-hour",
        historical_cutoff=cutoff.isoformat(),
        training="Up to 32 equally spaced complete donor dates per trust; all sites; rotating, evenly spaced slots; max 1024 rows, up to 16 slots per date",
        scoring="Equal trust; daily peak magnitude CRPS scaled by sum of site training means; nominal 80% coverage and width; peak timing; paired 3999 shared 14-day calendar-block bootstrap",
        query="Single simultaneous call at 48 times x all sites. Use ranks of actual noise-inclusive predictive draws. No stochastic smoothing of the 64 fixed Chronos Large values.",
        input_archive_sha256=digest(STUDY / "chronos3/large/d01/large_c32768.npz"),
    )
    (DEST / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(
        f"Registered {SCOPE} under {scope_hash}; contexts {min(x['context_rows'] for x in outcomes)}–{max(x['context_rows'] for x in outcomes)}",
        flush=True,
    )


def infer(trusts=None):
    import torch
    from epicl import EpICLRegressor

    p = json.loads((DEST / "protocol.json").read_text())
    assert digest(DEST / "cases.csv") == p["cases_sha256"]
    assert digest(DEST / "contexts.csv") == p["context_manifest_sha256"]
    contexts = pd.read_csv(DEST / "contexts.csv")
    weights = Path(os.environ["EPICL_WEIGHTS"])
    assert {name: digest(weights / name) for name in WEIGHTS} == WEIGHTS
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    out = DEST / "joint_draws"
    out.mkdir(exist_ok=True)
    for row in contexts.itertuples(index=False):
        if trusts is not None and row.trust_id not in trusts:
            continue
        file = DEST / "inputs" / f"t{row.trust_id:02d}.npz"
        assert digest(file) == row.input_sha256
        with np.load(file) as h:
            x, y, query, seeds, cases = (
                h[k] for k in ("xtrain", "ytrain", "query", "seeds", "cases")
            )
        start = monotonic()
        target = out / file.name
        if target.exists():
            with np.load(target) as saved:
                np.testing.assert_array_equal(saved["cases"], cases)
                assert saved["input_sha"].item() == row.input_sha256
                assert saved["draws"].shape == (len(cases), MEMBERS, row.query_rows)
            continue
        estimator = EpICLRegressor(
            size="large",
            latent=False,
            n_estimators=1,
            kv_cache=True,
            rff=None,
            weights=str(weights),
            device="cuda",
            n_jobs=2,
            random_state=0,
        ).fit(x, y)
        draws = np.empty((len(cases), MEMBERS, row.query_rows), dtype="float64")
        for i, block in enumerate(query):
            samples = estimator.sample_joint(
                block, n_samples=MEMBERS, noise=True, random_state=int(seeds[i])
            )
            assert samples.shape == draws[i].shape and np.isfinite(samples).all()
            draws[i] = samples
            if i == 0:
                print(
                    f"{row.trust}: first complete joint matrix {samples.shape}, {monotonic() - start:.1f}s",
                    flush=True,
                )
        temp = out / (target.stem + ".tmp.npz")
        np.savez(temp, draws=draws, cases=cases, input_sha=row.input_sha256)
        temp.replace(target)
        print(
            f"{row.trust}: {len(cases)} complete joint forecasts in {monotonic() - start:.1f}s",
            flush=True,
        )


def score():
    from chronos3_large_trust import direct_cases
    from chronos3_trust_scenarios import shared_scenarios
    from copula import grids, order, pack
    from copula_scores import score_day
    from design import DATES
    from horizon_comparisons import intervals, paired
    from horizon_design import TZ
    from horizon_joint import eligibility

    p = json.loads((DEST / "protocol.json").read_text())
    assert digest(DEST / "cases.csv") == p["cases_sha256"]
    assert digest(DEST / "contexts.csv") == p["context_manifest_sha256"]
    cases = pd.read_csv(DEST / "cases.csv", parse_dates=["day"])
    context = pd.read_csv(DEST / "contexts.csv").set_index("trust_id")
    keys = pd.read_parquet(STUDY / "issues.parquet").query("split == 'test'")
    with np.load(STUDY / "panel.npz") as a:
        arrays = {key: a[key] for key in ("utc", "y")}
    mask = keys.scheduled.to_numpy() & eligibility(keys, arrays)
    large = STUDY / "chronos3/large/d01/large_c32768.npz"
    assert digest(large) == p["input_archive_sha256"]
    with np.load(large) as a:
        np.testing.assert_array_equal(a["row"], np.flatnonzero(mask))
        d, y, q = pack(keys.loc[mask], a["forecast"], arrays)
    local = pd.to_datetime(arrays["utc"], unit="ns", utc=True).tz_convert(TZ).tz_localize(None)
    first, last = DATES["main"][:2]
    scale = np.nanmean(
        arrays["y"][(local.normalize() >= first) & (local.normalize() <= last)],
        axis=0,
        dtype="float64",
    )
    rows, diagnostics = [], []
    for tid, block in cases.groupby("trust_id", sort=True):
        source = DEST / "inputs" / f"t{tid:02d}.npz"
        target = DEST / "joint_draws" / source.name
        assert digest(source) == context.loc[tid, "input_sha256"]
        with np.load(source) as a, np.load(target) as b:
            js = a["site_indices"]
            np.testing.assert_array_equal(a["cases"], block.case)
            np.testing.assert_array_equal(b["cases"], a["cases"])
            assert b["input_sha"].item() == context.loc[tid, "input_sha256"]
            samples = b["draws"].reshape(len(block), MEMBERS, 48, len(js))
        slots = pd.Index(d).get_indexer(block.day)
        assert (slots >= 0).all() and np.isfinite(samples).all()
        ties = 0
        for row, i, raw in zip(block.itertuples(index=False), slots, samples, strict=True):
            margin = grids(q[i][:, js], MEMBERS)
            draws = np.take_along_axis(margin, order(raw), axis=0)
            np.testing.assert_array_equal(np.sort(draws, axis=0), margin)
            ties += int((np.diff(np.sort(raw, axis=0), axis=0) == 0).sum())
            actual = y[i][:, js]
            assert np.isfinite(actual).all()
            vals = score_day(draws, actual, scale[js])
            rows.append(dict(group=row.group, day=row.day, sites=len(js), method="epicl", **vals))
        diagnostics.append(
            dict(
                trust_id=tid,
                cases=len(block),
                site_slots=len(block) * 48 * len(js),
                preserved_marginal_values=len(block) * MEMBERS * 48 * len(js),
                sample_ties=ties,
                draws_sha256=digest(target),
            )
        )
    epicl = pd.DataFrame(rows)
    assert len(epicl) == SCOPE[0]
    controls, _, _ = shared_scenarios(True)
    arms = pd.concat(
        [epicl, controls, direct_cases().assign(method="direct_max")], ignore_index=True
    )
    metrics = [
        "peak_ncrps",
        "peak_crps_kwh",
        "peak_coverage80",
        "peak_width80_kwh",
        "peak_timing_mae_h",
        "peak_timing_crps_h",
        "aggregate_ncrps",
        "aggregate_coverage80",
        "aggregate_width80_kwh",
        "energy_score",
        "variogram_score",
    ]
    anchor = pd.Timestamp(DATES["main"][4])
    summary, comparisons = [], []
    for method, frame in arms.groupby("method", sort=False):
        sel = [k for k in metrics if k in frame and frame[k].notna().all()]
        absolute = frame.set_index(["group", "day"], verify_integrity=True)[sel].sort_index()
        vals = intervals(absolute, anchor, 14, True, "all_dates_14d")
        for val in vals.to_dict("records"):
            summary.append(
                dict(
                    method=method,
                    metric=val["metric"],
                    value=val["change"],
                    lo=val["lo"],
                    hi=val["hi"],
                    trusts=val["groups"],
                    trust_days=val["group_days"],
                    dates=val["dates"],
                    unit=val["unit"],
                )
            )
        if method != "epicl":
            diff = paired(epicl, frame, sel, ["peak_actual_kwh", "sites", "site_scale_sum_kwh"])
            assert len(diff) == SCOPE[0]
            comp = intervals(diff, anchor, 14, True, "all_dates_14d")
            comparisons.append(comp.assign(method="epicl", reference=method))
    summary = pd.DataFrame(summary)
    # Match the already published trust controls independently on the same measurements.
    prior = (
        pd.read_csv(TRUST / "trust_scenario_scores.csv")
        .query("model == 'chronos3_large'")
        .set_index("method")
    )
    for key in ["peak_ncrps", "peak_crps_kwh", "peak_coverage80", "peak_width80_kwh"]:
        now = summary.query("metric == @key").set_index("method")
        np.testing.assert_allclose(now.loc[prior.index, "value"], prior[key], rtol=1e-10)
    for name, table in [
        ("scores", summary),
        ("paired", pd.concat(comparisons, ignore_index=True)),
        ("rank_checks", pd.DataFrame(diagnostics)),
    ]:
        temp = DEST / (name + ".tmp.csv")
        table.to_csv(temp, index=False)
        temp.replace(DEST / (name + ".csv"))
    temp = DEST / "trust_days.tmp.parquet"
    arms.drop(columns="model").to_parquet(temp, index=False)
    temp.replace(DEST / "trust_days.parquet")
    print(
        summary.query(
            "metric in ['peak_ncrps','peak_coverage80','peak_width80_kwh','peak_timing_mae_h']"
        )
        .pivot(index="method", columns="metric", values="value")
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "infer", "score"))
    parser.add_argument("--trusts", nargs="+", type=int)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "infer":
        infer(args.trusts)
    else:
        score()
