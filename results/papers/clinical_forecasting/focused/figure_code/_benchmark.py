"""Shared layout and scores of the draft's accuracy figure (float ``fig2_float``, printed as Fig. 4):
half-hourly forecasts of electricity imports, panels a (example week), b (comparators by lead),
c (history and model size by lead), d (per-site difference) and e (quantile reliability). Style,
colours and wording come from ``_nature``; this module fixes only what the five panels share.

Rows: a is full width; b and c share a row, d and e share a row. Both halves of a row use the same
height and margins, so their axes line up. b and c also share the x positions (leads) and the
y-axis range and wording: both show, at each lead, the distribution across the 77 sites of a
paired difference "forecast minus Chronos-3 Large (32,768 half-hours)" in CRPS points.

Reference line: in b, c and d every value is a difference from Chronos-3 Large with 32,768
half-hours, so the zero line *is* that model and is drawn as its line (foundation blue, thin,
solid; ``REFERENCE_MODEL_LINE``), listed in the key under c. The same blue solid line is
Chronos-3 Large in e, whose dashed grey zero line keeps its usual meaning (nominal).

Keys: b lists its three comparators and the mean with its interval; c lists its three Chronos
comparators and the reference line; e uses the colours of b and the reference line of c (one
encoding per model across the figure, no marker shapes: those belong to the site groups).

Scores (recomputed with the manuscript's recipe, ``clinical_forecasting/analysis/benchmark.py``):
per scored half-hour the 13-quantile CRPS (``score.crps13``) on the test panel of each lead
(``score.test_cases``, ``score.Panel``), divided by the site's fixed pre-test mean import. These
are summed by 14-day block and site and cached in ``cache/fig2_block_sums_dNN.parquet`` (with the
forecast files' size and modification time; a changed forecast file triggers a recompute). Paired
differences, their 95% intervals (3,999 draws of 14-day blocks, seed 413, the multinomial weights
of ``Panel.paired``) and per-site intervals (``site_paired`` of the advance-information scorer)
are recomputed from the cache. ``check_published`` asserts every drawn mean and interval against
``analysis/benchmark.csv``, ``analysis/pairs.csv``, ``analysis/site_pairs.csv``, the v2 score
table and Supplementary Table 3 (``all_forecasts.tex``).

No site index, code, trust or postcode is written to ``out/``; the cache keeps the roster column
``j`` only (an array position).
"""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _nature as N  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

FROZEN = N.DRAFT / "figures"  # fig2a_fan_data.csv (panel a keeps the draft's frozen data)
ANALYSIS = N.DRAFT / "analysis"  # benchmark.csv, pairs.csv, site_pairs.csv (published numbers)
SUPPLEMENT_TABLE = N.DRAFT / "all_forecasts.tex"  # Supplementary Table 3
TABLE1 = N.DRAFT / "table1.tex"
RELIABILITY = N.V2_FIG / "fig2e_reliability_data.csv"
V2_SCORES = N.V2_FIG / "fig2_scores/summary.csv"  # v2 scorer, full precision, all leads
V2 = N.ROOT / "results/experiments/hospital_forecast_v2"
V2_CODE = N.ROOT / "code/scripts/hospital_forecast_v2"
CACHE = HERE / "cache"

# Panel heights (mm) and legend rows by row of the figure. The three rows together keep the height
# of the earlier layout (173 mm), which the float needs to fit its page.
ROW = {"a": 47.0, "bc": 70.0, "de": 56.0}
LEGEND_ROWS = {"a": 1, "bc": 4, "de": 1}

LEADS = (1, 2, 7, 14)
DRAWS = 3999
SEED = 413
BLOCK_DAYS = 14

# Forecast keys -> the draft's names (Table 1, Supplementary Table 3, text).
REFERENCE = "large_c32768_none"  # Chronos-3 Large, meter readings alone, 32,768 half-hours
NAME = {
    "weekly_analogue": "Weighted mean over eight weeks",
    "kde_holiday": "Kernel density with holidays as Sundays",
    "lgb_long": "LightGBM, 52 weeks and calendar",
    "lgb_long_refit": "LightGBM, refitted every 28 days",
    "large_c672_none": "Chronos-3 Large, 672 half-hours",
    "large_c8192_none": "Chronos-3 Large, 8,192 half-hours",
    "base_c32768_none": "Chronos-3 Base, 32,768 half-hours",
    REFERENCE: "Chronos-3 Large, 32,768 half-hours",
}
MODELS = list(NAME)  # scored and cached at every lead
# Rows of Supplementary Table 3 (all_forecasts.tex) and Table 1 (table1.tex) for the same keys.
SUPPLEMENT_ROW = {
    "weekly_analogue": "Weighted mean over eight weeks",
    "kde_holiday": "Kernel density with holidays as Sundays",
    "lgb_long": "Additional predictors from 52 weeks",
    "lgb_long_refit": "Same predictors, refitted every 28 days",
    "large_c672_none": "Chronos-3 Large, 672 half-hours",
    "large_c8192_none": "Chronos-3 Large, 8,192 half-hours",
    "base_c32768_none": "Chronos-3 Base, 32,768 half-hours",
    REFERENCE: "Chronos-3 Large, 32,768 half-hours",
}
TABLE1_ROW = {
    "weekly_analogue": "Weighted mean over eight weeks",
    "kde_holiday": "Kernel density with holidays as Sundays",
    "lgb_long": "LightGBM, 52 weeks and calendar",
    "lgb_long_refit": "LightGBM, refitted every 28 days",
    REFERENCE: "Chronos-3 Large, meter readings alone",
}

# Comparators of b (fixed order simple to complex; role colours of _nature.MODEL_STYLE) and of c
# (Chronos family: lightness of the foundation blue, light to dark = 672 and 8,192 half-hours of
# Chronos-3 Large, then Chronos-3 Base; the full foundation blue stays Chronos-3 Large's own).
COMPARATORS_B = ["weekly_analogue", "kde_holiday", "lgb_long"]
COMPARATORS_C = ["large_c672_none", "large_c8192_none", "base_c32768_none"]


def _mix(colour: str, other: str, t: float) -> str:
    """``t`` parts of ``colour`` and ``1 - t`` of ``other`` (sRGB)."""
    a, b = np.array(to_rgb(colour)), np.array(to_rgb(other))
    return to_hex(t * a + (1 - t) * b)


BLUE = N.ROLE["foundation"]
# New local constant (reported): lightness steps of the foundation blue for Chronos variants.
CHRONOS_SHADES = {
    "large_c672_none": _mix(BLUE, "#FFFFFF", 0.5),  # light tint
    "large_c8192_none": _mix(BLUE, "#FFFFFF", 0.76),  # mid tint
    "base_c32768_none": _mix(BLUE, "#000000", 0.62),  # dark shade
}
COLOUR = {
    "weekly_analogue": N.ROLE["rule"],
    "kde_holiday": N.ROLE["statistical"],
    "lgb_long": N.ROLE["trained"],
    "lgb_long_refit": N.ROLE["trained"],
    REFERENCE: BLUE,
    **CHRONOS_SHADES,
}
# Chronos-3 Large (32,768 half-hours) as the zero line of b, c and d (new local constant, reported).
REFERENCE_MODEL_LINE = dict(
    color=BLUE, linewidth=N.LW["reference"] * 1.2, linestyle="-", zorder=1.5
)

# Shared y-axis of b and c. The differences run from -1.1 to 36 points: a few acute sites score far
# worse with the simple rules, while the Chronos contrasts lie within a point of zero. Both panels
# therefore plot asinh(d / ASINH_WIDTH) * ASINH_WIDTH: linear within about +-1 point, logarithmic
# beyond. Values, means and intervals are transformed before drawing, so the violins are densities
# of what the eye sees; tick labels give points.
ASINH_WIDTH = 1.0
DIFF_TICKS = (-1, 0, 1, 2, 5, 10, 20, 40)
DIFF_LIMITS = (-1.6, 42.0)
# Distribution geometry in lead units (leads at x = 0, 1, 2, 3).
SLOT = 0.27  # offset between the three distributions of one lead
VIOLIN = 0.25  # violin width
POINT = 1.3  # point diameter (points)
SWATCH_ALPHA = 0.3  # key swatch (the violin fill is 0.22 under points at 0.7)


def transform(y):
    """Display coordinate of a difference in points (see ASINH_WIDTH)."""
    return ASINH_WIDTH * np.arcsinh(np.asarray(y, dtype=float) / ASINH_WIDTH)


def name(key: str) -> str:
    return NAME[key]


def legend_text(text: str) -> str:
    """Legend entry: lower case, product names keep their capitals."""
    return text if text.startswith(N.PRODUCT_NAMES) else text[:1].lower() + text[1:]


def model_handle(key: str) -> tuple:
    """Key handle of a model: fill and line in its colour (a violin with its median in b and c, a
    line in e)."""
    c = COLOUR[key]
    return (
        Patch(facecolor=c, edgecolor="none", alpha=SWATCH_ALPHA),
        Line2D([], [], color=c, lw=N.LW["secondary"]),
    )


def mean_handle() -> tuple:
    """Key handle of the mean with its 95% interval (white diamond on a black bar)."""
    bar = Line2D(
        [],
        [],
        marker="|",
        markersize=8.5,
        markeredgewidth=N.INTERVAL["linewidth"],
        color=N.INTERVAL["color"],
        linestyle="none",
    )
    diamond = Line2D([], [], **{k: v for k, v in N.MEAN_MARKER.items() if k != "zorder"})
    return (bar, diamond)


def reference_handle() -> Line2D:
    return Line2D([], [], **{k: v for k, v in REFERENCE_MODEL_LINE.items() if k != "zorder"})


def key(fig, handles, labels, align: str) -> None:
    """One column of the row's key, flush with the panel edge next to the gutter."""
    from matplotlib.legend_handler import HandlerTuple

    N.legend_below(
        fig,
        handles,
        labels,
        ncol=1,
        align=align,
        handlelength=2.0,
        handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)},
    )  # overlaid parts


def model_line(key: str) -> dict:
    """Line of a model in e: role colour and MODEL_STYLE line style, no marker; the main model is
    drawn heavier."""
    model = {REFERENCE: "Chronos-3 Large"}.get(key, NAME[key])
    role, ls = N.MODEL_STYLE[model]
    main = key == REFERENCE
    return dict(
        color=N.ROLE[role],
        linestyle=ls,
        lw=N.LW["primary" if main else "secondary"],
        zorder=4 if main else 3,
    )


def two_lines(label: str) -> str:
    """Axis label with its unit on a second line (long labels on short axes)."""
    head, unit = label.rsplit(" (", 1)
    return f"{head}\n({unit}"


def by_lead(name_: str, comparators: list[str], handles, labels, align: str) -> None:
    """Panels b and c: at each lead, the distribution across sites of "comparator minus Chronos-3
    Large (32,768 half-hours)" in CRPS points for each comparator, with the equal-site mean and its
    paired block-bootstrap 95% interval; the zero line is Chronos-3 Large. Writes out/<name_>.*"""
    fig, ax = N.panel("half", ROW["bc"], legend_rows=LEGEND_ROWS["bc"])
    N.style_axis(ax, grid="y")
    ax.axhline(0.0, **REFERENCE_MODEL_LINE)
    rows = []
    for i, lead in enumerate(LEADS):
        check_published(lead)
        reference = mean_crps(lead)[REFERENCE]
        for k, comp in enumerate(comparators):
            s, site = paired(lead, comp, REFERENCE)
            check_pair(s)
            assert s["draws"] == DRAWS and s["sites"] == 77
            v = site.change.to_numpy()
            assert transform(v.min()) > transform(DIFF_LIMITS[0]) and v.max() < DIFF_LIMITS[1]
            pos = i + (k - (len(comparators) - 1) / 2) * SLOT
            N.distribution(
                ax,
                pos,
                transform(v),
                COLOUR[comp],
                width=VIOLIN,
                mean=float(transform(s["mean"])),
                ci=tuple(transform([s["lo"], s["hi"]])),
                point_size=POINT,
                seed=100 * lead + k,
            )
            common = dict(
                lead=lead,
                model=comp,
                name=NAME[comp],
                reference=NAME[REFERENCE],
                reference_crps=reference,
            )
            rows.append(
                dict(
                    common,
                    statistic="mean",
                    rank=np.nan,
                    change=s["mean"],
                    lo=s["lo"],
                    hi=s["hi"],
                    sites_reference_better=s["sites_b_better"],
                    sites=s["sites"],
                    draws=s["draws"],
                    blocks=s["blocks"],
                )
            )
            rows.append(dict(common, statistic="median", rank=np.nan, change=float(np.median(v))))
            rows.extend(
                dict(common, statistic="site", rank=r + 1, change=x)
                for r, x in enumerate(np.sort(v))
            )
    ax.set_xticks(range(len(LEADS)), [f"{x:g}" for x in LEADS])
    ax.set_xlim(-0.55, len(LEADS) - 0.45)
    ax.tick_params(axis="x", length=0)
    ax.set_yticks(transform(DIFF_TICKS), [f"{t:g}".replace("-", "\u2212") for t in DIFF_TICKS])
    ax.set_ylim(*transform(DIFF_LIMITS))
    ax.set_xlabel(N.LABELS["lead"])
    ax.set_ylabel(two_lines(N.LABELS["crps_difference"]))
    key(fig, handles, labels, align)
    data = pd.DataFrame(rows)
    ints = ["rank", "sites_reference_better", "sites", "draws", "blocks"]
    data[ints] = data[ints].astype("Int64")
    data["y_drawn"] = transform(data.change)
    N.save(fig, name_, data=data)


# --------------------------------------------------------------------------- #
# Scores
# --------------------------------------------------------------------------- #
def _v2():
    """The v2 ``common`` and ``score`` modules from their own folder."""
    for mod in ("common", "score"):
        loaded = sys.modules.get(mod)
        if loaded is not None and Path(loaded.__file__).resolve().parent != V2_CODE:
            raise ImportError(f"another '{mod}' module is already imported: {loaded.__file__}")
    sys.path.insert(0, str(V2_CODE))
    try:
        common = importlib.import_module("common")
        score = importlib.import_module("score")
    finally:
        sys.path.remove(str(V2_CODE))
    return common, score


def _forecast(lead: int, key: str) -> Path:
    return V2 / "forecasts" / f"d{lead:02d}" / f"{key}.npy"


def _stamp(lead: int) -> dict:
    return {
        k: (_forecast(lead, k).stat().st_size, _forecast(lead, k).stat().st_mtime_ns)
        for k in MODELS
    }


def _compute(lead: int) -> pd.DataFrame:
    """Sum over scored half-hours of CRPS / site scale, by 14-day block and site, per model."""
    common, score = _v2()
    a, roster = common.load_panel()
    cases = score.test_cases(lead)
    panel = score.Panel(cases, a, roster, block_days=BLOCK_DAYS)
    blocks = np.unique(panel.block)
    nb, ns = len(blocks), panel.sites.max() + 1
    cell = np.searchsorted(blocks, panel.block) * ns + panel.site
    n = np.bincount(cell, minlength=nb * ns).reshape(nb, ns)[:, panel.sites]
    frames = []
    for key in MODELS:
        q = np.load(_forecast(lead, key), mmap_mode="r")
        assert len(q) == len(cases), (lead, key, len(q), len(cases))
        v = score.crps13(panel.y, q[panel.mask].astype("float64"))
        s = np.bincount(cell, weights=v / panel.scale, minlength=nb * ns).reshape(nb, ns)[
            :, panel.sites
        ]
        bb, jj = np.meshgrid(np.arange(nb), panel.sites, indexing="ij")
        frames.append(
            pd.DataFrame(
                dict(
                    lead=lead,
                    model=key,
                    block=bb.ravel(),
                    j=jj.ravel(),
                    sum=s.ravel(),
                    n=n.ravel(),
                    slots=len(panel.y),
                )
            )
        )
        print(f"  d{lead:02d} {key}: {100 * np.mean(s.sum(0) / n.sum(0)):.4f}", flush=True)
    out = pd.concat(frames, ignore_index=True)
    stamp = _stamp(lead)
    out["file_size"] = out.model.map({k: v[0] for k, v in stamp.items()}).astype("int64")
    out["file_mtime_ns"] = out.model.map({k: v[1] for k, v in stamp.items()}).astype("int64")
    return out


def block_sums(lead: int) -> pd.DataFrame:
    """Cached block x site sums of scaled CRPS (recomputed if a forecast file changed)."""
    path = CACHE / f"fig2_block_sums_d{lead:02d}.parquet"
    if path.exists():
        d = pd.read_parquet(path)
        seen = d.groupby("model")[["file_size", "file_mtime_ns"]].first()
        fresh = set(seen.index) == set(MODELS) and all(
            (seen.loc[k, "file_size"], seen.loc[k, "file_mtime_ns"]) == v
            for k, v in _stamp(lead).items()
        )
        if fresh:
            return d
    print(f"scoring lead {lead} (cache {path.name})", flush=True)
    CACHE.mkdir(exist_ok=True)
    d = _compute(lead)
    d.to_parquet(path, index=False)
    return d


def _matrices(lead: int):
    """{model: (blocks x sites) sums}, the common counts (blocks x sites) and the site columns j."""
    d = block_sums(lead)
    out, counts, sites = {}, None, None
    for key, part in d.groupby("model", sort=False):
        s = part.pivot(index="block", columns="j", values="sum")
        n = part.pivot(index="block", columns="j", values="n")
        if counts is None:
            counts, sites = n.to_numpy(), s.columns.to_numpy()
        assert np.array_equal(n.to_numpy(), counts) and np.array_equal(s.columns, sites)
        out[key] = s.to_numpy()
    return out, counts, sites


def weights(n_blocks: int) -> np.ndarray:
    """The multinomial block weights of ``Panel.paired`` (same generator, seed and call)."""
    return np.random.default_rng(SEED).multinomial(
        n_blocks, np.full(n_blocks, 1 / n_blocks), size=DRAWS
    )


def mean_crps(lead: int) -> dict:
    """Mean CRPS (% of pre-test mean import, sites weighted equally) by model."""
    S, n, _ = _matrices(lead)
    return {k: 100 * float(np.mean(s.sum(0) / n.sum(0))) for k, s in S.items()}


def paired(lead: int, a: str, b: str):
    """Difference a - b in CRPS points: (summary dict, per-site frame).

    Summary: equal-site mean with the 95% interval of ``Panel.paired`` and the number of sites with
    a positive difference (b better). Per site: the site's difference with the 95% interval of
    ``site_paired`` (same draws; a draw in which the site has no scored half-hour is skipped)."""
    S, n, sites = _matrices(lead)
    s = S[a] - S[b]
    site = s.sum(0) / n.sum(0)
    w = weights(len(s))
    ss, nn = w @ s, w @ n
    ok = (nn > 0).all(axis=1)
    boot = 100 * np.mean(ss[ok] / nn[ok], axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    with np.errstate(invalid="ignore", divide="ignore"):
        site_boot = np.where(nn > 0, ss / nn, np.nan)
    site_lo, site_hi = 100 * np.nanquantile(site_boot, [0.025, 0.975], axis=0)
    summary = dict(
        lead=lead,
        a=a,
        b=b,
        mean=100 * float(site.mean()),
        lo=float(lo),
        hi=float(hi),
        draws=int(ok.sum()),
        blocks=len(s),
        sites=len(site),
        sites_b_better=int((site > 0).sum()),
        sites_a_better=int((site < 0).sum()),
    )
    per_site = pd.DataFrame(
        dict(lead=lead, a=a, b=b, j=sites, change=100 * site, lo=site_lo, hi=site_hi)
    )
    return summary, per_site


def site_groups() -> pd.Series:
    """Roster column j -> site group of ``N.GROUP3_ORDER`` (acute, other inpatient, other clinical)."""
    r = pd.read_csv(V2 / "roster.csv").set_index("j")
    g = np.select([r.acute, r.inpatient], ["acute", "other inpatient"], "other clinical")
    assert not (r.acute & ~r.inpatient).any()
    return pd.Series(g, index=r.index, name="group")


# --------------------------------------------------------------------------- #
# Published numbers
# --------------------------------------------------------------------------- #
def _tex_rows(path: Path) -> dict[str, list[float]]:
    rows = {}
    for line in path.read_text().splitlines():
        parts = [p.strip() for p in line.rstrip("\\ ").split("&")]
        if len(parts) == 7 and re.fullmatch(r"\d+\.\d\d", parts[1]):
            rows[parts[0]] = [float(x) for x in parts[1:5]]
    return rows


def check_published(lead: int) -> None:
    """Assert the recomputed mean CRPS of every cached model against the published tables."""
    crps = mean_crps(lead)
    bench = pd.read_csv(ANALYSIS / "benchmark.csv")
    v2 = pd.read_csv(V2_SCORES)
    supp, t1 = _tex_rows(SUPPLEMENT_TABLE), _tex_rows(TABLE1)
    col = LEADS.index(lead)
    for key, value in crps.items():
        row = bench[bench.lead.eq(lead) & bench.model.eq(key)]
        if len(row):
            assert abs(value - row.crps.item()) < 1e-6, (lead, key, value, row.crps.item())
        row = v2[v2.lead.eq(lead) & v2.model.eq(key)]
        assert len(row) == 1 and abs(value - row.crps.item()) < 1e-6, (lead, key, value)
        assert abs(round(value, 2) - supp[SUPPLEMENT_ROW[key]][col]) < 1e-9, (lead, key, value)
        if key in TABLE1_ROW:
            assert abs(round(value, 2) - t1[TABLE1_ROW[key]][col]) < 1e-9, (lead, key, value)


def check_pair(summary: dict) -> None:
    """Assert a model-minus-reference summary against analysis/pairs.csv (reference minus model)
    where the pair was published, and its mean against the published CRPS of both models."""
    lead, a, b = summary["lead"], summary["a"], summary["b"]
    crps = mean_crps(lead)
    assert abs(summary["mean"] - (crps[a] - crps[b])) < 1e-9
    p = pd.read_csv(ANALYSIS / "pairs.csv")
    row = p[p.lead.eq(lead) & p.model.eq(b) & p.rival.eq(a)]
    if len(row):
        r = row.iloc[0]
        assert abs(summary["mean"] + r.change) < 1e-6, (summary, r.change)
        assert abs(summary["lo"] + r.hi) < 1e-6 and abs(summary["hi"] + r.lo) < 1e-6, (summary, r)
        assert summary["sites_b_better"] == r.sites_better and summary["draws"] == r.draws
        assert summary["blocks"] == r.blocks and summary["sites"] == r.sites
