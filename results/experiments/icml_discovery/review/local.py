"""Repeat the energy-constrained comparison with locally trained quantile forecasts."""

from collect import P, ROOT, TASKS, row, pd

rows = []
for name in TASKS[:5]:
    v = row(pd.read_csv(P / f"{name}_local_budget.csv"), "joint_fit")
    b = row(
        pd.read_csv(P / f"{name}_local_controls.csv").query("power==.20"), "joint_fit", "scalar"
    )
    rows.append([name, v.skill, v.low, v.high, 100 * (1 - v["mean"] / b.ref_mean)])
d = pd.DataFrame(rows, columns=["task", "skill", "low", "high", "scalar_skill"])
assert (d.scalar_skill < 0).all() and (d.skill > 0).sum() == 4
d.to_csv(ROOT / "local.csv", index=False)
