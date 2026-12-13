"""Measure half-hourly import at physical meters, fixed sites and complete measured trusts.

Run `chronos_full_context.py predict`, `chronos3_large_trust.py infer` and
`chronos3_hierarchy.py infer` in the pinned Large inference environment.
Then run `chronos3_hierarchy.py score` in the study environment. For the matched
control, also run the inference commands with 672 inputs (use `--short-control`
for this script) and score the hierarchy with `--short-control`.
A case uses the same fixed trust roster and each of the 48 observed half-hours at all
levels. Singleton meter forecasts reuse their identical site contexts. Only the sum
of point forecasts is interpreted as bottom-up at the next level.
"""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from chronos3_peak import reference
from chronos_full_context import LARGE, LARGE_ID, LARGE_REVISION
from horizon_design import LEADS, at_lead
from windows import OUT

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "code/data"
STUDY = OUT / "main"
DEST = LARGE / "hierarchy"
TRUST = STUDY / "chronos3/large_max_context/trust"
CONTEXT = 32768


def meter_data(roster, site_y, site_hist, timestamps):
    directory = DATA / "processed/elec/meter"
    members = pd.read_parquet(directory / "series_index.parquet")
    members = members.loc[members.site_code.isin(roster.site)].copy()
    active = members.coverage_in_grid.ge(0.10)
    active |= ~active.groupby(members.site_code).transform("any") & members.n_observed.gt(0)
    members = members.loc[active].sort_values(["site_code", "series_id"]).reset_index(drop=True)
    raw = pd.read_parquet(directory / "wide_raw.parquet", columns=members.series_id.to_list())
    utc = pd.to_datetime(timestamps, unit="ns", utc=True)
    raw = raw.reindex(utc)
    source = ds.dataset(DATA / "interim/consumption_halfhourly.parquet")
    flagged = source.to_table(
        columns=["mpxn", "datetime"],
        filter=(ds.field("energy_type") == "elec")
        & ds.field("mpxn").isin(members.series_id)
        & (ds.field("is_estimated") | ds.field("is_interpolated")),
    ).to_pandas()
    rows = raw.index.get_indexer(flagged.datetime)
    cols = raw.columns.get_indexer(flagged.mpxn)
    values = raw.to_numpy(dtype=np.float64, copy=True)
    valid = (rows >= 0) & (cols >= 0)
    values[rows[valid], cols[valid]] = np.nan
    # Match the study's nonnegative import and causal fill convention.
    frame = pd.DataFrame(values).where(lambda x: x >= 0)
    filled = frame.ffill(limit=2).fillna(frame.shift(336)).ffill().fillna(0).to_numpy("float32")
    observed = frame.to_numpy(dtype=np.float32)
    members["site_j"] = members.site_code.map(roster.set_index("site").j)
    members["meters_per_site"] = members.groupby("site_code").site_code.transform("size")
    single = members.loc[members.meters_per_site.eq(1)]
    np.testing.assert_array_equal(observed[:, single.index], site_y[:, single.site_j.to_numpy()])
    np.testing.assert_array_equal(filled[:, single.index], site_hist[:, single.site_j.to_numpy()])
    return members, observed, filled


def inputs(lead):
    joint = reference()
    roster = pd.read_csv(STUDY / "roster.csv").reset_index(names="j")
    roster = roster.loc[roster.organisation_name.isin(joint.group)]
    test = pd.read_parquet(STUDY / "issues.parquet").query("split == 'test'").reset_index(drop=True)
    with np.load(STUDY / "panel.npz") as a:
        arrays = {key: a[key] for key in ["utc", "y", "hist"]}
    k = at_lead(test, arrays, lead)
    arrays["horizon"] = int((k["first"] + k.n - k["last"] - 1).max())
    sites = (
        joint[["group", "day"]]
        .merge(
            roster[["organisation_name", "site", "j"]],
            left_on="group",
            right_on="organisation_name",
        )
        .merge(
            k.reset_index(names="site_row")[["day", "j", "site_row", "first", "last", "n"]],
            on=["day", "j"],
            validate="one_to_one",
        )
        .sort_values("site_row")
        .reset_index(drop=True)
    )
    assert (sites.n == 48).all()
    np.testing.assert_array_equal(
        sites.groupby(["group", "day"]).size().sort_index(),
        joint.set_index(["group", "day"]).sites.sort_index(),
    )
    members, raw, hist = meter_data(roster, arrays["y"], arrays["hist"], arrays["utc"])
    meters = (
        sites.rename(columns={"j": "site_j"})
        .merge(members.reset_index(names="j")[["j", "site_j", "meters_per_site"]], on="site_j")
        .sort_values(["site_row", "j"])
        .reset_index(drop=True)
    )
    return joint, sites, meters, raw, hist, arrays


def native_quantiles(
    model, keys, history, horizon, batch_size, id_keys, path, context, native=False
):
    from chronos3_forecast import forecast
    from foundation import LEVELS

    ids = keys[id_keys].to_numpy()
    levels = model.quantiles if native else LEVELS
    if path.exists():
        with np.load(path) as previous:
            np.testing.assert_array_equal(previous["keys"], ids)
            assert previous["quantiles"].shape == (len(keys), 48, len(levels))
        return
    if not keys["last"].ge(context - 1).all():
        raise ValueError("An origin predates the required context")
    grid = forecast(
        model,
        keys,
        {"hist": history},
        context,
        batch_size,
        horizon=horizon,
        levels=levels,
        sort=False,
    )[:, :48]
    assert np.isfinite(grid).all()
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        extras = {"levels": levels, "raw": grid} if native else {}
        np.savez(tmp, keys=ids, quantiles=np.maximum(np.sort(grid, axis=-1), 0), **extras)
    Path(tmp.name).replace(path)
    print(f"{path.name}: {len(keys)} node-days", flush=True)


def infer(batch_size, leads, short_control, native=False):
    import torch
    from chronos import Chronos3Pipeline

    torch.set_num_threads(2)
    model = Chronos3Pipeline.from_pretrained(
        LARGE_ID,
        revision=LARGE_REVISION,
        local_files_only=True,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    assert model.model_context_length == CONTEXT
    dest = DEST / "c672" if short_control else DEST
    if native:
        dest = dest / "native"
    context = 672 if short_control else CONTEXT
    dest.mkdir(parents=True, exist_ok=True)
    for lead in leads:
        joint, sites, meters, _, hist, arrays = inputs(lead)
        extra = meters[meters.meters_per_site.gt(1)]
        native_quantiles(
            model,
            extra,
            hist,
            arrays["horizon"],
            batch_size,
            ["site_row", "j"],
            dest / f"meter_quantiles_d{lead:02d}.npz",
            context,
            native,
        )
        if lead != 1:
            # D1 uses the separately verified direct trust replay. Sum the identical
            # fixed roster's causal site histories for the additional leads as well.
            js = sites[["group", "j"]].drop_duplicates().groupby("group", sort=True).j
            trust_codes, histories = [], []
            for group, members in js:
                trust_codes.append(group)
                histories.append(arrays["hist"][:, members.to_numpy()].sum(axis=1, dtype=float))
            origins = sites[["group", "day", "first", "last", "n"]].drop_duplicates()
            origins = joint[["group", "day"]].merge(
                origins, on=["group", "day"], validate="one_to_one"
            )
            origins["j"] = pd.Index(trust_codes).get_indexer(origins.group)
            assert (origins.j >= 0).all()
            native_quantiles(
                model,
                origins,
                np.column_stack(histories).astype("float32"),
                arrays["horizon"],
                batch_size,
                ["first", "j"],
                dest / f"trust_quantiles_d{lead:02d}.npz",
                context,
                native,
            )


def case_stats(frame, node, observed, median, q=None, probabilities=None):
    """Sufficient statistics per node-day for equal-node loss and pooled interval coverage."""
    from uncertainty import prob_stats

    assert observed.shape == median.shape and observed.shape == (len(frame), 48)
    if not np.isfinite(observed).all() or not np.isfinite(median).all():
        raise ValueError("All methods require a complete observed meter tree")
    stat = pd.DataFrame(
        {
            "day": frame.day.to_numpy(),
            "node": frame[node].to_numpy(),
            "energy": observed.sum(1, dtype=float),
            "abs_error": abs(observed - median).sum(1, dtype=float),
            "hours": 48,
        }
    )
    if q is not None and probabilities is not None:
        from uncertainty import crps

        assert q.shape == (*observed.shape, len(probabilities)) and np.isfinite(q).all()
        lo, hi = [q[..., list(probabilities).index(p)] for p in (0.1, 0.9)]
        stat["crps"] = (
            crps(observed.ravel(), q.reshape(-1, len(probabilities)), probabilities)
            .reshape(-1, 48)
            .sum(1)
        )
        stat["coverage80"] = ((observed >= lo) & (observed <= hi)).sum(1)
        stat["width80"] = (hi - lo).sum(1, dtype=float)
    elif q is not None:
        assert (
            q.shape == (*observed.shape, 13)
            and np.isfinite(q).all()
            and (np.diff(q, axis=-1) >= 0).all()
        )
        scores = prob_stats(q.reshape(-1, 13), observed.ravel())
        for name in ("crps", "coverage80", "width80"):
            stat[name] = scores[name].reshape(-1, 48).sum(1, dtype=float)
    return stat


def summarize(level, method, stats):
    res = stats.groupby("node").sum(numeric_only=True)
    positive = res.energy.gt(0)
    result = dict(
        level=level,
        method=method,
        nodes=len(res),
        positive_nodes=int(positive.sum()),
        node_days=len(stats),
        dates=stats.day.nunique(),
        readings=int(res.hours.sum()),
        nmae=100 * (res.abs_error[positive] / res.energy[positive]).mean(),
        pooled_nmae=100 * res.abs_error.sum() / res.energy.sum(),
        ncrps=100 * (res.crps[positive] / res.energy[positive]).mean() if "crps" in res else np.nan,
        coverage80=100 * res.coverage80.sum() / res.hours.sum() if "coverage80" in res else np.nan,
        width80_kwh=res.width80.sum() / res.hours.sum() if "width80" in res else np.nan,
    )
    if "crps" in stats:
        loss = scaled_loss_interval(stats, stats.crps)
        np.testing.assert_allclose(result["ncrps"], loss["change_pp"])
        result.update(ncrps_lo=loss["lo"], ncrps_hi=loss["hi"])
        blocks = (stats.day - stats.day.min()).dt.days // 14
        totals = stats[["coverage80", "hours"]].groupby(blocks).sum()
        draws = block_draws(len(totals))
        draws_covered = 100 * (draws @ totals.coverage80) / (draws @ totals.hours)
        result["coverage80_lo"], result["coverage80_hi"] = np.quantile(
            draws_covered, [0.025, 0.975]
        )
    return result


def sum_lower(frame, upper, id_cols, x):
    data = (
        pd.DataFrame(x, dtype=float)
        .groupby(pd.MultiIndex.from_frame(frame[id_cols]), sort=False)
        .sum()
    )
    return data.reindex(pd.MultiIndex.from_frame(upper[id_cols])).to_numpy()


def original_history(row, original, level, lead):
    """Fraction of the last 32,768 slots with original readings before each forecast."""
    counts = np.vstack(
        [
            np.zeros((1, original.shape[1]), dtype=np.int32),
            np.cumsum(np.isfinite(original), axis=0, dtype=np.int32),
        ]
    )
    end = row["last"].to_numpy() + 1
    j = row.j.to_numpy()
    assert np.min(end) >= CONTEXT
    filled = counts[end, j] - counts[end - CONTEXT, j]
    return dict(
        level=level,
        lead=lead,
        context=CONTEXT,
        node_days=len(row),
        original_slots=int(filled.sum()),
        total_slots=int(CONTEXT * len(row)),
        original_pct=100 * filled.mean() / CONTEXT,
        median_original_pct=100 * np.median(filled) / CONTEXT,
        min_original_pct=100 * filled.min() / CONTEXT,
    )


def block_draws(n):
    return np.random.default_rng(413).multinomial(n, np.full(n, 1 / n), size=999)


def cancellation(level, leaf, parent, lead):
    """Cancellation of the same leaf errors at fixed timestamps, weighted by energy."""
    a = leaf.groupby("day")[["abs_error", "energy"]].sum()
    b = parent.groupby("day")[["abs_error", "energy"]].sum().reindex(a.index)
    np.testing.assert_allclose(a.energy, b.energy, rtol=2e-6)
    if not (b.abs_error <= a.abs_error + 1e-2).all():
        raise ValueError("Summed leaf errors exceed the sum of absolute leaf errors")
    block = (a.index - a.index.min()).days // 14
    ea = a.groupby(block).abs_error.sum().to_numpy()
    eb = b.groupby(block).abs_error.sum().to_numpy()
    n = len(ea)
    resamples = block_draws(n)
    low, high = np.quantile(100 * (1 - (resamples @ eb) / (resamples @ ea)), [0.025, 0.975])
    return dict(
        lead=lead,
        level=level,
        meter_pooled_nmae=100 * a.abs_error.sum() / a.energy.sum(),
        aggregated_pooled_nmae=100 * b.abs_error.sum() / b.energy.sum(),
        cancelled_pct=100 * (1 - eb.sum() / ea.sum()),
        lo=low,
        hi=high,
        blocks=n,
    )


def scaled_loss_interval(stats, losses):
    """Resample whole 14-day blocks, retaining the same weights across all nodes."""
    blocks = (stats.day - stats.day.min()).dt.days // 14

    def cells(x):
        return x.groupby([blocks, stats.node]).sum().unstack(fill_value=0).to_numpy(dtype=float)

    energy = cells(stats.energy)
    change = cells(losses)
    use = energy.sum(0) > 0
    energy, change = energy[:, use], change[:, use]
    n = len(energy)
    draws = block_draws(n)
    den = draws @ energy
    ok = (den > 0).all(1)
    if ok.sum() < 2:
        raise ValueError("Insufficient supported bootstrap replicates")
    boot = 100 * ((draws[ok] @ change) / den[ok]).mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        change_pp=100 * (change.sum(0) / energy.sum(0)).mean(),
        lo=lo,
        hi=hi,
        draws=int(ok.sum()),
        blocks=n,
    )


def paired_interval(level, candidate, reference, records, metric="nmae"):
    a, b = records[candidate], records[reference]
    np.testing.assert_array_equal(a[["day", "node", "energy"]], b[["day", "node", "energy"]])
    losses = "abs_error" if metric == "nmae" else "crps"
    return dict(
        level=level,
        method=candidate,
        reference=reference,
        metric=metric,
        **scaled_loss_interval(a, a[losses] - b[losses]),
    )


def node_grids(lead, joint, sites, meters, context, native=False):
    dest = DEST / "c672" if context == 672 else DEST
    if native:
        dest = dest / "native"
    if lead == 1:
        trust_path = TRUST / "c672" if context == 672 else TRUST
        if native:
            trust_path = trust_path / "native"
        cases = pd.read_parquet(trust_path / "cases.parquet")
        np.testing.assert_array_equal(cases[["group", "day"]], joint[["group", "day"]])
        trust_q = np.load(trust_path / "halfhour_quantiles.npy", mmap_mode="r")
    else:
        with np.load(dest / f"trust_quantiles_d{lead:02d}.npz") as trust_grid:
            ids = joint[["group", "day"]].merge(
                sites[["group", "day", "first"]].drop_duplicates(),
                on=["group", "day"],
                validate="one_to_one",
            )
            ids["j"] = pd.Index(sorted(ids.group.unique())).get_indexer(ids.group)
            np.testing.assert_array_equal(trust_grid["keys"], ids[["first", "j"]])
            trust_q = trust_grid["quantiles"]
    site_dir = LARGE.parent / "native" if native else LARGE
    with np.load(site_dir / f"d{lead:02d}/large_c{context}.npz") as site_grid:
        take = pd.Index(site_grid["row"]).get_indexer(sites.site_row)
        if (take < 0).any():
            raise ValueError("Missing scored site origin")
        site_q = site_grid["forecast"][take, :48]
    meter_q = np.empty((len(meters), 48, site_q.shape[-1]), dtype=np.float32)
    singleton = meters.meters_per_site.eq(1)
    take = sites.set_index("site_row").index.get_indexer(meters.loc[singleton, "site_row"])
    meter_q[singleton] = site_q[take]
    with np.load(dest / f"meter_quantiles_d{lead:02d}.npz") as meter_grid:
        np.testing.assert_array_equal(meter_grid["keys"], meters.loc[~singleton, ["site_row", "j"]])
        meter_q[~singleton] = meter_grid["quantiles"]
    return {"meter": meter_q, "site": site_q, "trust": trust_q}


def score(lead, short_control=False, native=False):
    from horizon_baselines import seasonal_indices

    joint, sites, meters, raw, hist, arrays = inputs(lead)
    grids = node_grids(lead, joint, sites, meters, CONTEXT, native)
    probs, mid = None, 6
    if native:
        with np.load(LARGE.parent / "native" / f"d{lead:02d}/large_c{CONTEXT}.npz") as archive:
            probs = archive["levels"]
        mid = list(probs).index(0.5)
    meter_q, site_q, trust_q = (grids[key] for key in ["meter", "site", "trust"])
    t = meters["first"].to_numpy()[:, None] + np.arange(48)
    m_actual = raw[t, meters.j.to_numpy()[:, None]]
    m_week = hist[
        seasonal_indices(t, meters["last"].to_numpy()[:, None], 336), meters.j.to_numpy()[:, None]
    ]
    s_t = sites["first"].to_numpy()[:, None] + np.arange(48)
    s_actual = arrays["y"][s_t, sites.j.to_numpy()[:, None]]
    s_week = arrays["hist"][
        seasonal_indices(s_t, sites["last"].to_numpy()[:, None], 336), sites.j.to_numpy()[:, None]
    ]
    s_bu = sum_lower(meters, sites, ["day", "site"], meter_q[:, :, mid])
    np.testing.assert_allclose(
        sum_lower(meters, sites, ["day", "site"], m_actual), s_actual, rtol=2e-6
    )
    t_actual = sum_lower(sites, joint, ["day", "group"], s_actual)
    np.testing.assert_allclose(t_actual.max(1), joint.peak_actual_kwh, rtol=2e-6)
    t_week = sum_lower(sites, joint, ["day", "group"], s_week)
    t_bu = sum_lower(sites, joint, ["day", "group"], site_q[:, :, mid])
    t_meter_bu = sum_lower(sites, joint, ["day", "group"], s_bu)
    multi = sites.site.isin(meters.loc[meters.meters_per_site.gt(1), "site"])
    short = {}
    if short_control:
        short = node_grids(lead, joint, sites, meters, 672, native)
        short["multi_meter_site"] = short["site"][multi]
    levels = [
        ("meter", meters, "j", m_actual, meter_q, m_week, {}),
        ("site", sites, "site", s_actual, site_q, s_week, {"sum_meters": s_bu}),
        (
            "trust",
            joint,
            "group",
            t_actual,
            trust_q,
            t_week,
            {"sum_sites": t_bu, "sum_meters": t_meter_bu},
        ),
        (
            "multi_meter_site",
            sites[multi],
            "site",
            s_actual[multi],
            site_q[multi],
            s_week[multi],
            {"sum_meters": s_bu[multi]},
        ),
    ]
    rows, pairs, errors = [], [], {}
    for level, frame, node, y, q, week, additional in levels:
        stats = {
            "direct": case_stats(frame, node, y, q[:, :, mid], q, probs),
            "weekly_persistence": case_stats(frame, node, y, week),
        }
        if short_control:
            short_q = short[level]
            stats["direct_c672"] = case_stats(frame, node, y, short_q[:, :, mid], short_q, probs)
            pairs.append(paired_interval(level, "direct", "direct_c672", stats, "ncrps"))
            pairs.append(paired_interval(level, "direct", "direct_c672", stats))
        for name, med in additional.items():
            stats[name] = case_stats(frame, node, y, med)
        if level == "meter":
            errors[level] = stats["direct"]
        elif level in ("site", "trust"):
            errors[level] = stats["sum_meters"]
        for name, stat in stats.items():
            rows.append(summarize(level, name, stat))
            if name not in ("direct", "direct_c672"):
                pairs.append(paired_interval(level, name, "direct", stats))
    overlap = [
        cancellation(level, errors["meter"], errors[level], lead) for level in ("site", "trust")
    ]
    history = [
        original_history(meters, raw, "meter", lead),
        original_history(sites, arrays["y"], "site", lead),
    ]
    trust_groups = sites[["group", "j"]].drop_duplicates().groupby("group", sort=True).j
    trust_raw = np.column_stack(
        [arrays["y"][:, members.to_numpy()].sum(1) for _, members in trust_groups]
    )
    trust_cases = sites[["day", "group", "last"]].drop_duplicates().copy()
    trust_cases["j"] = pd.Index(sorted(sites.group.unique())).get_indexer(trust_cases.group)
    history.append(original_history(trust_cases, trust_raw, "trust", lead))
    return (
        pd.DataFrame(rows).assign(lead=lead),
        pd.DataFrame(pairs).assign(lead=lead),
        pd.DataFrame(overlap),
        pd.DataFrame(history),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["infer", "score", "check"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--native-grid", action="store_true")
    parser.add_argument(
        "--short-control",
        action="store_true",
        help="Infer the 672-input control or add its paired scores.",
    )
    parser.add_argument("--leads", type=int, nargs="+", choices=LEADS, default=LEADS)
    args = parser.parse_args()
    if args.step == "infer":
        infer(args.batch_size, args.leads, args.short_control, args.native_grid)
    elif args.step == "score":
        results = [score(lead, args.short_control, args.native_grid) for lead in args.leads]
        for name, tables in zip(
            ["scores", "paired", "cancellation", "history_coverage"],
            zip(*results, strict=True),
            strict=True,
        ):
            table = pd.concat(tables, ignore_index=True)
            dest = (DEST / "native" if args.native_grid else DEST) / (name + ".csv")
            if dest.exists():
                existing = pd.read_csv(dest)
                table = pd.concat(
                    [existing.loc[~existing.lead.isin(args.leads)], table], ignore_index=True
                )
            temp = dest.with_suffix(".tmp")
            table.sort_values([k for k in ("lead", "level", "method") if k in table]).to_csv(
                temp, index=False
            )
            temp.replace(dest)
        print(pd.concat([r[0] for r in results]).round(2).to_string(index=False))
    else:
        joint, sites, meters, raw, hist, a = inputs(args.leads[0])
        print(
            len(joint),
            len(sites),
            len(meters),
            meters.j.nunique(),
            int(meters.meters_per_site.gt(1).sum()),
        )
