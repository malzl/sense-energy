"""Paired signs and uncertainty for the gain at every issue time."""

from dual_stats import D, band, boot, ft, np, pd, stats


def run():
    data = pd.read_csv(D / "identity.csv")
    rows = []
    for src in ("sense", "uci"):
        meta, _ = stats(src)
        for model in ("bolt", "c2"):
            folder = "forecast_transfer" if model == "bolt" else "issue_c2_exact"
            part = data.query("source==@src and model==@model").sort_values("extra")
            reps = []
            for r in range(4):
                t = h = 0
                for i in range(5):
                    with np.load(
                        ft.OUT.parent / folder / "folds" / f"{src}-r{r}-f{i}-incumbent.npz"
                    ) as f:
                        a, _, c, _ = ft.design(len(f["train"]), r, i)
                        assert np.array_equal(f["train"], a) and np.array_equal(f["test"], c)
                        x = f["cr"][:, 1:].astype(float)
                        t += x * a.repeat(2)[:, None] / 3
                        h += x * c.repeat(2)[:, None]
                reps.append(np.column_stack([t, h]))
            t, h = np.split(boot(np.stack(reps), meta), 2, axis=1)
            np.testing.assert_allclose(t[0], part.training, atol=1.0e-6)
            np.testing.assert_allclose(h[0], part.withheld, atol=1.0e-6)
            y = np.stack([h[:, :1] - h[:, 1:], t[:, :1] - t[:, 1:]], axis=1)
            residuals = y[5:] - y[0]
            sd = residuals.std(axis=0, ddof=1)
            assert sd.min() > 0
            radius = sd * np.percentile(np.max(np.abs(residuals) / sd, axis=(1, 2)), 95)
            robust = (y[0, 0] > radius[0]) & (-y[0, 1] > radius[1])
            print(src, model, "both signs outside simultaneous bands", np.where(robust)[0] + 1)
            for i, typ in enumerate(("value", "apparent")):
                for k, v in enumerate(y[:, i].T):
                    rows.append(
                        [
                            src,
                            model,
                            k + 1,
                            typ,
                            *band(v),
                            v[0] - radius[i, k],
                            v[0] + radius[i, k],
                            int(robust[k]),
                        ]
                    )
    pd.DataFrame(
        rows,
        columns=[
            "source",
            "model",
            "extra",
            "contrast",
            "value",
            "lo",
            "hi",
            "min_run",
            "max_run",
            "simultaneous_lo",
            "simultaneous_hi",
            "reversal_supported",
        ],
    ).to_csv(D / "reversal_intervals.csv", index=False)


if __name__ == "__main__":
    run()
