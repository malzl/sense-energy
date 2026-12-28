from pathlib import Path
import pandas as pd


def intervals():
    x = pd.read_csv(Path(__file__).parent / "tables/repetitions.csv").set_index(
        ["src", "metric"], verify_integrity=True
    )
    names = [
        ("train", "Update on training records"),
        ("held", "Update on withheld records"),
        ("gap", "Gap"),
        ("update", "Update on subsequent dates"),
        ("extra_points", "Additional gain from retraining"),
        ("narrowing", "Reduction in gap with random times"),
        ("uniform_early_cost", "Change at 16:30 with random times"),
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
