"""Build the common comparison and detailed results from the aggregate draws."""

from pathlib import Path
import pandas as pd
import transfer_tables as tt

DIR = Path(__file__).parent
SOLVERS = {"bolt": "Bolt Tiny", "c2": "Chronos-2"}
ARMS = tuple(tt.METHODS)[:4]


def make(root=DIR / "tables"):
    df = pd.read_csv(root / "issue_values.csv").set_index(
        ["model", "src", "arm", "metric", "extra"], verify_integrity=True
    )
    stats = pd.read_csv(root / "issue_checks.csv").set_index(
        ["model", "src", "arm"], verify_integrity=True
    )

    def row(items):
        return " & ".join(items) + r"\\"

    headline = [
        row(
            [
                "Dataset",
                "Model",
                "Pretrained",
                "16:30 only",
                "Midnight only",
                "Random origin",
                "Windows",
            ]
        ),
        r"\midrule",
    ]
    detail = []
    gain = [
        row(
            [
                "Dataset",
                "Model",
                r"$F(s)$",
                r"$F(t)$",
                r"$F(s)-F(t)$",
                r"$R(s)$",
                r"$R(t)$",
                r"$R(s)-R(t)$",
            ]
        ),
        r"\midrule",
    ]
    gap = [
        row(
            [
                "Dataset",
                "Training",
                r"In-sample (\%)",
                r"Held out (\%)",
                r"Later (\%)",
                "Gap (points)",
                "Updates",
            ]
        ),
        r"\midrule",
    ]
    weather = []
    for src, label in tt.DATA.items():
        if src != "sense":
            for t in (headline, gain, gap, detail):
                t.append(r"\midrule")
        for k, model in SOLVERS.items():
            ds = label if k == "bolt" else ""

            def r(a, m, i=15):
                return df.loc[k, src, a, m, i]

            headline.append(
                row(
                    [ds, model, tt.interval(r("initial", "later"))]
                    + [
                        tt.interval(r(a, "policy"))
                        for a in ("incumbent", "midnight", "uniform", "native")
                    ]
                )
            )
            cols = [ds, model]
            for z, loss in [("fine_gain", "fine_loss"), ("gain", "lost")]:
                cols.extend(
                    [tt.fmt(r("incumbent", z, i)["mean"], 2) for i in [0, 15]]
                    + [tt.interval(r("incumbent", loss), 2)]
                )
            gain.append(row(cols))
            if k != "c2":
                continue
            for i, a in enumerate(ARMS):
                check = stats.loc[k, src, a]
                start = [label if i == 0 else "", tt.METHODS[a]]
                detail.append(
                    row(
                        start
                        + [tt.fmt(r(a, "later_loss", t)["mean"], 2) for t in (0, 15)]
                        + [
                            tt.interval(r(a, "policy")),
                            f"{check.wins:.0f}/{check.total:.0f}",
                        ]
                    )
                )
                gap.append(
                    row(
                        start
                        + [tt.fmt(r(a, t)["mean"]) for t in ("train", "held", "later")]
                        + [tt.interval(r(a, "gap")), f"{check['median']:.0f}"]
                    )
                )
    for a in ARMS:
        weather.append(
            row(
                ["09:00 only" if a == "incumbent" else tt.METHODS[a]]
                + [
                    tt.interval(df.loc["bolt", "noaa", a, key, 15])
                    for key in ("train", "held", "later", "policy")
                ]
            )
        )
    return {
        k: "\n".join(v)
        for k, v in dict(
            policy=headline, detail=detail, transfer=gain, gaps=gap, weather=weather
        ).items()
    }


def check():
    m = (DIR.parent / "main.tex").read_text()
    a = (DIR.parent / "supplements.tex").read_text()
    for key, body in make().items():
        assert body in (m if key == "policy" else a), key


if __name__ == "__main__":
    for k, v in make().items():
        print(k, v, sep="\n")
