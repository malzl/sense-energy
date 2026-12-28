"""Reconcile all plots and tables of the research review with the paired comparisons."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.resolve()
J = ROOT.parent
P = J / "preserved"
TASKS = (
    "proenfo_gfc12",
    "proenfo_gfc14",
    "proenfo_gfc17",
    "ercot_1H",
    "entsoe_1H",
    "neso",
    "europe",
)
LABELS = (
    "GEFCom 2012",
    "GEFCom 2014",
    "GEFCom 2017",
    "ERCOT",
    "ENTSO-E",
    "Great Britain",
    "14 countries",
)


def row(t, method, ref="history", metric="ramp"):
    s = t[(t.method == method) & (t.ref == ref) & (t.metric == metric)]
    assert len(s) == 1, (len(s), method, ref, metric)
    return s.iloc[0]


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=0.0, atol=2.0e-7)


def collect():
    records = []
    soft = pd.read_csv(J / "soft/scores.csv").query('period=="full"')
    for num, (task, label) in enumerate(zip(TASKS, LABELS, strict=True)):
        extended = num >= 5
        controls = pd.read_csv(
            (J / "extended" / f"{task}_controls.csv")
            if extended
            else P / f"{task}_chronos_controls.csv"
        )
        if extended:
            controls = controls.query('period=="full"')
            name = "protected20_joint_fit"
        else:
            controls = controls.query("power==.2")
            name = "joint_fit"
        simple = row(controls, name)
        joint = row(controls, name, "joint_control")
        scalar = row(controls, name, "scalar")
        p = pd.read_csv(J / f"schedules/{task}_chronos_scores.csv")
        l = pd.read_csv(J / f"schedules/{task}_chronos_weights.csv").set_index("method")
        current = row(p, "box")
        for k in ("mean", "ref_mean", "diff", "low", "high", "skill"):
            check(current[k], simple[k])
        alt = row(p, "budget")
        check(alt["mean"], row(pd.read_csv(P / f"{task}_chronos_budget.csv"), "joint_fit")["mean"])
        menu = row(p, "windows")
        signed = row(p, "recharge")
        free = row(p, "free")
        for c in ("box", "windows", "budget", "recharge"):
            assert row(p, c, metric="peak")["diff"] == 0
        source = "extended" if extended else "chronos"
        test = pd.read_csv(P / f"{task}_{source}_windows.csv")
        for key in ("changed", "strict", "realised", "remaining", "peak", "reduction_crps"):
            check(row(test, "protected", metric=key)["diff"], 0.0)
        check(row(test, "free")["mean"], free["mean"])
        check(row(test, "protected")["mean"], simple["mean"])
        check(
            row(test, "free", metric="changed")["mean"],
            soft.query('task==@task and method=="free"').changed.iat[0],
        )
        delta = row(test, "free", metric="realised")
        cost = pd.read_csv(P / f"{task}_{source}_provision.csv")
        bill = row(cost, "protected", metric="pinball_90")
        chance = row(cost, "protected", metric="short_90")
        record = dict(
            task=task,
            label=label,
            N=simple.N,
            series=simple.series,
            blocks=simple.blocks,
            better=simple.negative,
            history=simple.ref_mean,
            protected=simple["mean"],
            diff=simple["diff"],
            lo=simple.low,
            hi=simple.high,
            skill=simple.skill,
            joint_skill=joint.skill,
            joint_lo=joint.low,
            joint_hi=joint.high,
            joint_wins=joint.negative,
            scalar_skill=scalar.skill,
            scalar_lo=scalar.low,
            scalar_hi=scalar.high,
            scalar_wins=scalar.negative,
            free_skill=free.skill,
            budget_skill=alt.skill,
            menu_skill=menu.skill,
            recharge_skill=signed.skill,
            free_peak_skill=row(p, "free", metric="peak").skill,
            changed=row(test, "free", metric="changed")["mean"],
            strict=row(test, "free", metric="strict")["mean"],
            realised=delta["diff"],
            realised_lo=delta.low,
            realised_hi=delta.high,
            share_box=l.loc["box", "protected"],
            share_budget=l.loc["budget", "protected"],
            share_menu=l.loc["windows", "protected"],
            share_charge=l.loc["recharge", "protected"],
            cost_skill=bill.skill,
            cost_lo=bill.low,
            cost_hi=bill.high,
            short_original=chance.ref_mean,
            short_new=chance["mean"],
        )
        if not extended:
            v = pd.read_csv(P / f"{task}_local_controls.csv").query("power==.2")
            record["local_skill"] = row(v, "joint_fit").skill
            record["local_scalar"] = row(v, "joint_fit", "scalar").skill
        records.append(record)
    table = pd.DataFrame(records)
    assert table.N.sum() == 2699
    assert (table.realised_lo < 0).all() and (table.realised_hi > 0).all()
    table.to_csv(ROOT / "weekly.csv", index=False)
    return table


if __name__ == "__main__":
    d = collect()
    print(
        d[
            [
                "label",
                "N",
                "series",
                "better",
                "skill",
                "lo",
                "hi",
                "joint_skill",
                "scalar_skill",
                "budget_skill",
                "menu_skill",
                "recharge_skill",
                "free_skill",
                "changed",
                "cost_skill",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    for c in (
        "skill",
        "joint_skill",
        "scalar_skill",
        "local_skill",
        "local_scalar",
        "free_skill",
        "changed",
        "cost_skill",
        "share_box",
        "share_budget",
        "share_menu",
        "share_charge",
        "budget_skill",
        "menu_skill",
        "recharge_skill",
    ):
        print(c, np.round([d.iloc[:5][c].median(), d[c].median()], 3))
