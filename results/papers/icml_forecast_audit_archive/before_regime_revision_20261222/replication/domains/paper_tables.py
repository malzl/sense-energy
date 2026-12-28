"""Verify the estimates and typeset the three tables in the eight-dataset comparison."""

from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
MODELS = {"bolt": "Bolt Tiny", "t3": "TimesFM 3.0", "t0": "T0 gamma"}
TASKS = {
    "sense": ("SENSE", "16:30", "00:00", "1 day"),
    "uci": ("Portugal", "16:30", "00:00", "1 day"),
    "noaa": ("Temperature", "09:00", "00:00", "2 days"),
    "seattle": ("Traffic speed", "04:45", "06:00", "4 hours"),
    "redset": ("Cloud workload", "10:45", "12:00", "4 hours"),
    "favorita": ("Transactions", "Mon.", "Next Mon.", "1 week"),
    "cases": ("COVID-19 cases", "Mon.", "Next Mon.", "1 week"),
    "admissions": ("Admissions", "Mon.", "Next Mon.", "1 week"),
}


def make():
    samples = pd.read_csv(TABLES / "samples.csv").set_index("source")
    stats = pd.read_csv(TABLES / "estimates.csv").set_index(
        ["source", "model", "stage", "arm", "metric"], verify_integrity=True
    )
    rows, counts = [], []
    for src, (name, early, update, horizon) in TASKS.items():
        s = samples.loc[src]
        cols = ["early_series", "early_targets", "later_series", "later_targets"]
        counts.append(
            " & ".join([name, early, update, horizon, *[f"{s[k]:,}" for k in cols]]) + r"\\"
        )
        if rows:
            rows.append(r"\addlinespace[3pt]")
        for key, model in MODELS.items():
            res = [name if key == "bolt" else "", model]
            for arm, metric in [
                ("fixed", "train"),
                ("fixed", "held"),
                ("fixed", "gap_pp"),
                ("alternate", "gap_pp"),
            ]:
                p = stats.loc[src, key, "selected", arm, metric]
                res.append(f"${p.value:.1f}$ [${p.lo:.1f}, {p.hi:.1f}$]".replace("-0.0", "0.0"))
            rows.append(" & ".join(res) + r"\\")
    return "\n".join(counts), "\n".join(rows), later(stats)


def later(stats):
    """Accuracy of the pretrained model and the benefit of updating on later dates."""
    rows = []
    for src, (name, *_) in TASKS.items():
        if rows:
            rows.append(r"\addlinespace[3pt]")
        for key, model in MODELS.items():
            res = [name if key == "bolt" else "", model]
            for metric in ("early", "midnight"):
                res.append(f"${stats.loc[src, key, 'later', 'base', metric].value:.2f}$")
            for arm in ("base", "fixed", "alternate"):
                p = stats.loc[src, key, "later", arm, "benefit"]
                res.append(f"${p.value:.1f}$ [${p.lo:.1f}, {p.hi:.1f}$]".replace("-0.0", "0.0"))
            rows.append(" & ".join(res) + r"\\")
    return "\n".join(rows)


def guide(stats):
    """How well the in-sample and held-out estimates anticipate the benefit on later dates."""
    s = stats.value.unstack("metric")
    est = s.xs("selected", level="stage").xs("fixed", level="arm")[["train", "held"]]
    truth = s.xs("later", level="stage").benefit.unstack("arm")
    return est.join(truth), est.sub(truth.fixed, axis=0).abs()


def check():
    paper = (HERE.parents[1] / "supplements.tex").read_text()
    for block in make():
        assert block in paper
    d = pd.read_csv(TABLES / "comparisons.csv")
    v = pd.read_csv(TABLES / "validation.csv")
    x = pd.read_csv(TABLES / "estimates.csv")
    s = pd.read_csv(TABLES / "samples.csv")
    assert (
        len(d) == 24 and len(v) == 960 and v.groupby(["source", "model", "arm"]).size().eq(20).all()
    )
    assert v.val_selected.le(v.val_initial + 1e-6).all()
    assert s.early_targets.sum() == 9030 and s.later_targets.sum() == 64741
    assert (d.gap_early_only_lo > 0).all()
    np.testing.assert_allclose(d.withheld - d.training, d.gap_early_only)
    assert ((d.training < 0) & (d.withheld > 0)).sum() == 13
    assert ((d.training_hi < 0) & (d.withheld_lo > 0)).sum() == 1
    assert (d.gain_update > 0).sum() == 22 and (d.gain_update_lo > 0).sum() == 18
    assert (d.gain_early_hi < 0).sum() == 1
    assert round(d.gain_update.median(), 2) == 2.71
    assert (x.query("stage=='selected' and metric=='absolute_gap_reduction'").lo > 0).sum() == 21
    for stage, numbers in {
        "selected": [8.96, 0.90],
        "4": [3.20, 0.38],
        "shared": [10.46, 0.69],
    }.items():
        p = x[(x.stage == stage) & (x.metric == "gap_pp")].pivot(
            index=["model", "source"], columns="arm", values="value"
        )
        assert (p.fixed > p.alternate.abs()).sum() == 24
        assert p[["fixed", "alternate"]].abs().median().round(2).tolist() == numbers
    a = d.loc[~d.dataset.isin(["SENSE", "Portugal"]), ["gap_early_only", "gap_alternating"]]
    assert len(a) == 18 and a.abs().median().round(2).to_list() == [8.96, 1.07]
    stats = x.set_index(["source", "model", "stage", "arm", "metric"], verify_integrity=True)
    both, error = guide(stats)
    assert len(both) == 24
    assert error.median().round(1).to_list() == [9.8, 1.8]
    assert (error.held < error.train).sum() == 20 and (both.train < both.fixed).sum() == 23
    assert (both.train * both.fixed < 0).sum() == 14 and (both.held * both.fixed < 0).sum() == 7
    assert (both.fixed < both.base).sum() == 17
    change = stats.xs("change_in_benefit", level="metric").xs("fixed", level="arm")
    assert (change.hi < 0).sum() == 10 and (change.lo > 0).sum() == 0
    print("The appendix tables and the eight-dataset comparisons agree with the aggregate results.")


if __name__ == "__main__":
    check()
