"""Aggregate observed inconsistencies between the scalar and joint forecasts."""

from charts import ROOT, TASKS, J, np, pd, plt, save, orange, teal, grey

d = pd.read_csv(ROOT / "weekly.csv")
v = pd.concat([pd.read_csv(J / f"ramp_bounds/{t}_witness.csv") for t in TASKS])
b = v.query('limit=="budget"')
a = (
    b.query("slack_points==0")
    .pivot(index="task", columns="law", values="incompatible")
    .loc[list(TASKS)]
)
u = b.query('slack_points==1 and law=="scalar"').set_index("task").loc[list(TASKS)]
g = b.query('slack_points==0 and law=="scalar"').set_index("task").loc[list(TASKS)]
r = b.query('slack_points==0 and law=="free"').set_index("task").loc[list(TASKS)]
assert a.scalar.sum() == 428 and a.free.sum() == 312 and u.incompatible.sum() == 282
t = a.assign(
    origins=g.origins, scalar_over_5=g.gap5, free_over_5=r.gap5, scalar_after_one=u.incompatible
)
t.to_csv(ROOT / "conflict.csv")
labels = d.label.to_numpy()
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.4), gridspec_kw={"wspace": 0.13})
y = np.arange(7)[::-1]
for i, (ax, v, j, col, title) in enumerate(
    zip(
        axes,
        [a.scalar, a.free],
        [g.gap5, r.gap5],
        [orange, teal],
        ["a   Separate ramp forecast", "b   Unrestricted mixture"],
    )
):
    ax.set(xlim=(0, 92), xticks=[0, 20, 40, 60, 80], yticks=y, ylim=(-0.5, 6.6))
    ax.set_yticklabels(labels if i == 0 else [])
    ax.set_xlabel("Forecasts ruled out (%)")
    ax.set_title(title, fontsize=9.6, weight="bold", loc="left", pad=5)
    ax.grid(axis="x")
    ax.barh(y, 100 * v / t.origins, color=col, height=0.52, alpha=0.27, lw=0)
    ax.barh(y, 100 * j / t.origins, color=col, height=0.52, lw=0)
save(fig, "incompatibility")
print(t[["origins", "scalar", "scalar_over_5", "free", "scalar_after_one"]])
