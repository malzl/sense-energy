"""Reconstruct the numerical rows of appendix tables from the score files."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def read(name):
    return pd.read_csv(ROOT / (name + ".csv"))


def rows(table):
    return "\n".join(" & ".join(row) + r" \\" for row in table)


def fmt(x):
    return f"${x:.2f}$" if x < 0 else f"{x:.2f}"


def rates():
    data = []
    for suffix in ("", "16", "32"):
        s = read("repeats" + suffix)
        data.append(
            s[(s.metric == "rate") & (s.ref == "random") & (s.N >= 96)].pivot(
                index="group", columns="method", values="ratio"
            )
        )
    for g, name in zip(
        ("Jena0", "Jena1", "ETT", "KDD", "solar"),
        ("Pressure", "Air temperature", "Transformer oil", "Wind power", "Solar power"),
    ):
        yield (
            [name]
            + [fmt(d.loc[g, a]) for a in ("ecc", "interval_envelope") for d in data]
            + [fmt(data[0].loc[g, a]) for a in ("whole", "restore")]
        )


def gains(name):
    d = read(name + "_scores")
    return d[d.ref == "native"].pivot(index="method", columns="metric", values="gain")


def controls():
    methods = {
        "ecc": "ECC-Q",
        "rank": "Midpoint ranks",
        "dual": "Dual coupling proxy",
        "dual_pit": "Dual coupling with past errors",
        "spline": "Linear spline mapping",
        "cubic": "Cubic trajectory smoothing",
        "ask": "AskTwice adaptation",
        "ask_ranks": "AskTwice ranks",
        "smooth": "Gaussian filter",
        "filter_project": "Projected Gaussian filter",
        "ridge": "Quadratic smoother",
        "direct": "Keep original ranks",
        "restore": "Restore midpoints",
        "relax": "Pair exchanges and interval sweeps",
        "lambda1_sweeps6": r"$\lambda=1$, six sweeps",
        "lambda16_sweeps6": r"$\lambda=16$, six sweeps",
        "lambda4_sweeps1": r"$\lambda=4$, one sweep",
        "lambda4_sweeps12": r"$\lambda=4$, twelve sweeps",
        "proposed": r"Interval assignment ($\lambda=4$, six sweeps)",
    }
    data = [gains("sensitivity_" + pop) for pop in ("public", "sites")]
    for a, name in methods.items():
        yield [name] + [
            fmt(d.loc[a, m]) if a in d.index else "---"
            for d in data
            for m in ("step", "ramp", "peak")
        ]


def thin():
    data = [gains("thin" + str(n)) for n in (8, 16, 32)]
    for a, name in [
        ("ecc", "ECC-Q"),
        ("rank", "Midpoint ranks"),
        ("whole", "Intact paths"),
        ("interval_envelope", "Interval assignment"),
        ("all", "All 64 paths"),
    ]:
        yield [name] + [", ".join(fmt(d.loc[a, m]) for m in ("step", "ramp")) for d in data]


def weather():
    data = []
    for name in ("early", "nhs"):
        d = read(name + "_tempclim_temp_scores")
        data.append(d[(d.method == "rank") & (d.ref == "prior")].set_index("metric"))
    for m, label in [
        ("average", "Daily total"),
        ("peak", "Daily peak"),
        ("step", "Half-hourly imports"),
        ("ramp", "Largest change"),
        ("increment", "Signed changes"),
    ]:
        yield [label] + [
            f"{d.loc[m, 'gain']:.2f} [{d.loc[m, 'low']:.2f}, {d.loc[m, 'high']:.2f}]" for d in data
        ]


if __name__ == "__main__":
    print(
        json.dumps(
            {f"__{f.__name__.upper()}__": rows(f()) for f in [rates, controls, thin, weather]}
        )
    )
