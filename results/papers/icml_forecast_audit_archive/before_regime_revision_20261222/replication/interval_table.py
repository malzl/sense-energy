from pathlib import Path
import pandas as pd


def intervals():
    x = pd.read_csv(Path(__file__).parent / "tables/repetitions.csv").set_index(
        ["src", "metric"], verify_integrity=True
    )
    names = [
        ("train", "In-sample benefit"),
        ("held", "Held-out benefit"),
        ("gap", "In-sample gap"),
        ("update", "Benefit on later dates"),
        ("extra_points", "Additional benefit of retraining"),
        ("narrowing", "Reduction in gap with random origins"),
        ("uniform_early_cost", "Change at 16:30 with random origins"),
    ]
    rows = []
    for key, label in names:
        line = [label]
        for src in ("sense", "uci"):
            z = x.loc[(src, key)]
            for kind in ("conditional", "joint"):
                lo, hi = z[kind + "_lo"], z[kind + "_hi"]
                line.append(f"[$" + f"{lo:.2f}" + r"$, $" + f"{hi:.2f}" + r"$]")
        rows.append(" & ".join(line) + r"\\")
    return "\n".join(rows)


if __name__ == "__main__":
    print(intervals())
