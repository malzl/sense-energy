"""Paired price of stronger protection and sensitivity across meters and time blocks."""

from weekly import (
    CACHE,
    CAPS,
    HERE,
    KEY,
    LABELS,
    NAMES_WEEKLY,
    PANELS,
    method,
    np,
    pd,
)


def load_test(cohort):
    with np.load(CACHE / f"{cohort}_test.npz") as z:
        m = pd.DataFrame({k: z[k] for k in ("j", "cluster", "day", "week", "b")})
        y = z["y"]
    audit = pd.read_csv(HERE / f"{cohort}_chronology.csv").query('split=="test"').iloc[0]
    assert len(m) == audit.cases and m.j.nunique() == audit.series
    assert (m.week == 0).all() and (m.groupby("j").day.diff().dropna() >= 7).all()
    assert (y >= 0.0).all()
    print(
        cohort, len(m), m.j.nunique(), "all-zero targets", int(np.sum(y.max(1) == 0.0)), flush=True
    )
    return m, y


def case_scores(cohort):
    panels = {}
    for tag in CAPS:
        with np.load(CACHE / f"{cohort}_{tag}_case_scores.npz") as z:
            panel = {}
            for key in z.files:
                name, _, metric = key.partition("_")
                metric = NAMES_WEEKLY.get(metric, metric)
                panel.setdefault(name, {})[metric] = z[key]
            for name in ("fixed", "separate"):
                np.testing.assert_array_equal(panel[name]["peak"], panel["history"]["peak"])
            for other in panels.values():
                for metric, v in panel["history"].items():
                    np.testing.assert_allclose(v, other["history"][metric], atol=1.0e-10, rtol=0.0)
            panels[tag] = panel
    return panels


def heterogeneity(m, obs, base):
    f = pd.DataFrame({"j": m.j, "day": m.day, "value": obs, "ref": base})
    # Equal weight within meter, then across meters. Removing a date
    # renormalises the remaining weeks of each series.
    avg = f.groupby("j")[["value", "ref"]].mean()
    ok = avg.ref > 0
    rel = 100 * (1 - avg.value[ok] / avg.ref[ok])
    assert len(rel) > 0
    loo = 100 * (1 - (avg.value.sum() - avg.value) / (avg.ref.sum() - avg.ref))
    dates = []
    for _, v in f.groupby("day"):
        t = f.drop(v.index).groupby("j")[["value", "ref"]].mean().mean()
        dates.append(100 * (1 - t.value / t.ref))
    return dict(
        meters=len(avg),
        positive_reference=ok.sum(),
        improved=(avg.value < avg.ref - 1e-12).sum(),
        median_meter_skill=rel.median(),
        p10_meter_skill=rel.quantile(0.10),
        p90_meter_skill=rel.quantile(0.90),
        min_drop_meter=loo.min(),
        max_drop_meter=loo.max(),
        min_drop_week=min(dates),
        max_drop_week=max(dates),
    )


def run():
    paired = []
    checks = []
    sensitivity = []
    for tag in CAPS:
        logs = pd.read_csv(HERE / f"weights_{tag}.csv")
        for key in ("joint_fit", "ramp_fit"):
            w = logs[logs.method == key][list(KEY)].to_numpy()
            np.testing.assert_allclose(w[0], w[1], atol=1.0e-11, rtol=0.0)
            np.testing.assert_allclose(w.sum(1), 1.0, atol=1.0e-11, rtol=0.0)
    for cohort in PANELS:
        task = "portugal_weekly_" + cohort
        m, y = load_test(cohort)
        records = case_scores(cohort)
        for tag, panel in records.items():
            ref = pd.read_csv(HERE / f"scores_{tag}.csv")
            sel = ref[(ref.task == task) & (ref.ref == "history")]
            for name in ("fixed", "separate"):
                selected = sel[sel.method == LABELS[name]].set_index("metric")
                for metric, vals in panel[name].items():
                    m1 = method.mass(m)
                    base = panel["history"][metric]
                    np.testing.assert_allclose(
                        m1 @ vals, selected.loc[metric, "mean"], atol=1.0e-10, rtol=0.0
                    )
                    np.testing.assert_allclose(
                        m1 @ (vals - base), selected.loc[metric, "diff"], atol=1.0e-10, rtol=0.0
                    )
                    if tag == "20" and metric in (
                        "ramp",
                        "total",
                        "scaled_mean",
                        "energy",
                        "variogram",
                        "rms_ramp",
                    ):
                        checks.append(
                            dict(
                                task=task,
                                method=LABELS[name],
                                metric=metric,
                                power=CAPS[tag],
                                cases=len(m),
                                zero_targets=int((y.max(1) == 0.0).sum()),
                                **heterogeneity(m, vals, base),
                            )
                        )
        for key in ("fixed", "separate"):
            for first, second in [("20", "00"), ("20", "05"), ("05", "00")]:
                compare = method.comparisons(
                    task, m, {"history": records[second][key], "stronger": records[first][key]}, 14
                )
                tab = compare[compare.method == "stronger"].copy()
                tab["method"] = LABELS[key]
                tab["ref"] = LABELS[key]
                tab["power"], tab["ref_power"] = CAPS[first], CAPS[second]
                tab["skill"] = 100 * (1 - tab["mean"] / tab.ref_mean)
                paired.append(tab)
            m0 = m.copy()
            m0["day"] = m0.day - m0.day.min()
            tab = method.comparisons(
                task, m0, {"history": records["20"]["history"], LABELS[key]: records["20"][key]}, 28
            )
            tab = tab[tab.method == LABELS[key]].copy()
            tab["power"] = 0.2
            tab["skill"] = 100 * (1 - tab["mean"] / tab.ref_mean)
            sensitivity.append(tab)
    pd.DataFrame(checks).to_csv(HERE / "heterogeneity.csv", mode="x", index=False)
    pd.concat(paired, ignore_index=True).to_csv(
        HERE / "power_comparison.csv", mode="x", index=False
    )
    pd.concat(sensitivity, ignore_index=True).to_csv(
        HERE / "long_blocks.csv", mode="x", index=False
    )
    print("Transfer, peak, reference forecast and score checks passed.", flush=True)


if __name__ == "__main__":
    method.configure()
    run()
