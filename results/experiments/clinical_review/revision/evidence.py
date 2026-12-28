"""Audit and bundle the aggregate review experiments. Do not copy case-level inputs."""

import hashlib
import importlib.metadata as md
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
CACHE = HERE / "private"
V2 = BASE.parent / "hospital_forecast_v2"


def read(stem):
    return pd.read_csv(HERE / (stem + ".csv"))


def require(d, **kwargs):
    for k, v in kwargs.items():
        d = d[d[k] == v]
    assert len(d) == 1, kwargs
    return d.iloc[0]


def check():
    counts = json.loads((HERE / "counts.json").read_text())
    assert (counts["site_half_hours"], counts["sites"], counts["meters"]) == (4434289, 77, 84)
    assert counts["outside_event_study"] == ["2022-12-26", "2022-12-27"]
    assert json.loads((CACHE / "rebuilt.json").read_text()) == json.loads(
        (V2 / "ledger.json").read_text()
    )
    kde = json.loads((V2 / "kde.json").read_text())
    found = {}
    replayed = {}
    for path in (CACHE / "classic").glob("d??_replay.json"):
        k = path.name[:3]
        entry = json.loads(path.read_text())
        assert entry == {v: kde[k][v]["selected"] for v in ["kde", "kde_holiday"]}
        replayed[k] = entry["kde_holiday"]
    for path in (CACHE / "classic").rglob("kde.json"):
        fresh = json.loads(path.read_text())
        for k, entry in fresh.items():
            if k == "rules":
                continue
            for key in ["kde", "kde_holiday"]:
                assert entry[key]["selected"] == kde[k][key]["selected"]
                np.testing.assert_allclose(
                    entry[key]["validation_wis"], kde[k][key]["validation_wis"], atol=1.0e-7
                )
            found[k] = entry["kde_holiday"]["selected"]
    assert sorted(set(found) | set(replayed)) == ["d01", "d02", "d07", "d14"]
    rep = read("repeatability")
    assert len(rep) == 20
    assert (
        rep.loc[
            (rep.variant == "24 rows 13 levels") & (rep.reference == "24 rows 103 levels"),
            "exact_cases",
        ].sum()
        == 128
    )
    assert len(read("morning")) == 16
    d = read("half_hour")
    assert set(d.lead) == {1, 2, 7, 14}
    assert d.crps.ge(0).all() and d.width80.ge(0).all()
    for model in ["tree", "native103", "native13", "nn_calendar", "nn_weather"]:
        assert require(d, group="all", model=model, lead=1).n == 1199016
    np.testing.assert_allclose(
        require(d, group="all", model="tree", lead=1).crps,
        require(d, group="all", model="lgb_long_temp", lead=1).crps,
        rtol=1.0e-6,
    )
    d = read("schedules")
    for period, n, old, fix in [
        ("Test", 3043, 75.76142988, 68.84038219),
        ("Earlier", 3288, 77.1, 72.8),
    ]:
        for rule, target in [("fixed hospital", fix), ("issued temperature", old)]:
            v = require(d, sample="all", period=period, group="acute", rule=rule)
            assert v.records == n and abs(v.capture - target) < 0.05
    assert d.reduction.between(-1e-8, 10.00001).all() and (d.full <= d.capture + 1e-6).all()
    f = require(read("feasibility"), group="acute", rule="continuous", hours=4)
    assert f.feasible == 918
    np.testing.assert_allclose(
        f.equal_site, require(d, rule="hindsight", period="Test", sample="all", group="acute").full
    )
    df = read("comparisons")
    assert df.loc[(df.blocks < 10) | (df.trusts < 4), "lo"].isna().all()
    assert (
        require(
            df,
            group="acute",
            sample="hot afternoon",
            period="Test",
            model="fresh Chronos",
            reference="fixed hospital",
            metric="capture",
        ).blocks
        == 6
    )
    for name in ["heat", "chronological"]:
        h = read(name)
        assert h.query("group=='acute' and sample=='all'").records.eq(1789).all()
        assert h.worse.between(0, 100).all()
    h = read("heat")
    assert h[h.scenario == "current"].thermal_pct.eq(0).all()
    ch = read("chronological")
    assert ch[ch.rule == "hindsight optional"].worse.eq(0).all()
    assert ch.acted.between(0, 100).all()
    d = read("peaks")
    for k, n in [("all sites", 21240), ("acute", 3043)]:
        assert require(d, group=k, model="native maximum", sample="all").records == n
    np.testing.assert_allclose(
        require(d, group="all sites", sample="all", model="historical").crps, 13.33, atol=0.006
    )
    t = read("tails")
    assert (t.above95 >= t.above99).all() and (t.above99 >= t.above999).all()
    assert read("portfolio").n.eq(1924).all()
    assert read("portfolio").trusts.eq(12).all()
    return dict(
        rebuilt="panel, roster and all case tables match",
        retuned_kde=found,
        validation_settings_replayed=replayed,
        python=sys.version.split()[0],
        versions={
            k: md.version(k)
            for k in ["numpy", "pandas", "torch", "lightgbm", "numba", "matplotlib"]
        },
        draft_sha256={
            k: hashlib.sha256((BASE / f"editorial/draft/{k}").read_bytes()).hexdigest()
            for k in ("main.pdf", "supplements.pdf")
        },
        files={p.name: len(pd.read_csv(p)) for p in sorted(HERE.glob("*.csv"))},
    )


def plot():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#c3cdd5",
            "xtick.color": "#3e5164",
            "ytick.color": "#24394d",
            "text.color": "#192e42",
        }
    )
    fig = plt.figure(figsize=(11, 8), facecolor="white")
    fig.text(0.055, 0.939, "How much does a four-hour shift reduce the daily peak?", fontsize=18)
    fig.text(
        0.055,
        0.90,
        "Six hospitals   /   1,789 hospital-days   /   electric heat with CHP retired   /   simulated operation",
        fontsize=11,
        color="#485e72",
    )
    z = read("chronological").query("scenario=='joint' and group=='acute'")
    rules = [
        "fixed",
        "season",
        "peak probability",
        "Chronos issued",
        "analogue",
        "refitted tree",
        "Chronos",
        "Chronos optional",
    ]
    labels = [
        "Fixed by hospital",
        "Season and day type",
        "Highest peak probability",
        "Chronos, single weather path",
        "Comparable days",
        "LightGBM",
        "Chronos",
        "Chronos, may skip a day",
    ]
    colors = [
        "#657a8b",
        "#657a8b",
        "#bf6040",
        "#bf6040",
        "#167f83",
        "#167f83",
        "#167f83",
        "#167f83",
    ]
    yy = np.arange(len(labels))
    for k, (title, sample, col) in enumerate(
        [
            ("All days", "all", "reduction"),
            ("Cold days", "cold day", "reduction"),
            ("Peak increased", "all", "worse"),
        ]
    ):
        x0 = [0.287, 0.526, 0.768][k]
        ax = fig.add_axes([x0, 0.286, 0.185, 0.472])
        ax.set_title(title, fontsize=12, loc="left", pad=10)
        values = z[z["sample"] == sample].set_index("rule").loc[rules, col].to_numpy()
        ax.hlines(yy, 0, values, color="#dfe6ea", lw=2, zorder=1)
        ax.scatter(values, yy, color=colors, s=48, edgecolor="white", linewidth=0.65, zorder=2)
        ax.set(yticks=yy, yticklabels=labels if k == 0 else [], ylim=(len(yy) - 0.5, -0.5))
        ax.tick_params(axis="both", length=0, pad=7)
        end = 4.4 if k < 2 else 40
        ax.set_xlim(0, end)
        ax.set_xticks(np.arange(0, 5) if k < 2 else np.arange(0, 41, 10))
        ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100, decimals=0))
        for i, v in enumerate(values):
            ax.text(
                v + 0.045 * end, i, f"{v:.2f}" if k < 2 else f"{v:.1f}", va="center", fontsize=9
            )
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.55, color="#e7ebee")
        ax.set_xlabel("Mean reduction" if k < 2 else "Share of all days", labelpad=9)
    fig.text(0.055, 0.812, "Ordered recharge", fontsize=12)
    fig.text(
        0.055,
        0.16,
        "The store starts full and recharges only after the shift. All rules have the same 33 possible starts.",
        fontsize=10,
    )
    fig.text(
        0.055,
        0.13,
        "Cold days are the 160 hospital-days below each site’s historical forecast temperature threshold.",
        fontsize=10,
    )
    fig.text(
        0.055,
        0.1,
        "Comparable days, LightGBM and Chronos use the same weather scenarios and maximise predicted kW saved.",
        fontsize=10,
    )
    fig.text(
        0.055,
        0.07,
        "The optional rule can skip a shift. A higher peak counts against the average. No actual storage dispatch was observed.",
        fontsize=10,
    )
    for ext in ("pdf", "png"):
        fig.savefig(HERE / ("ordered_recharge." + ext), dpi=152)
    plt.close(fig)


def bundle():
    manifest = check()
    plot()
    (HERE / "checks.json").write_text(json.dumps(manifest, indent=2) + "\n")
    files = [
        f
        for f in HERE.iterdir()
        if f.is_file() and f.suffix in {".py", ".sh", ".json", ".md", ".csv", ".pdf", ".png"}
    ]
    assert all((HERE / k) in files for k in ["README.md", "METHODS.md", "reproduce.sh"])
    files.append(BASE / "window/decision.py")
    with ZipFile(HERE / "evidence.zip", "w", compression=ZIP_DEFLATED) as z:
        for f in sorted(files):
            assert f.parent in (HERE, BASE / "window")
            z.write(f, f.relative_to(BASE))
    with ZipFile(HERE / "evidence.zip") as z:
        assert z.testzip() is None
        print(len(z.namelist()), "verified files")


if __name__ == "__main__":
    if "--plot" in sys.argv:
        plot()
    else:
        bundle()
