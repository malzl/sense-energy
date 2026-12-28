"""Share of optimism left at each origin: gradient similarity at the pretrained weights against cross-fitting.

    python similarity_report.py
"""

import design as D
import numpy as np
import pandas as pd
from report import TABLES

NAMES = {"bolt_tiny": "bolt", "c2": "c2"}


def main():
    rows = []
    for name, short in NAMES.items():
        for src in D.SOURCES:
            path = D.OUT / "similarity" / f"{name}-{src}.npz"
            if not path.exists():
                print("missing", path.name)
                continue
            dots = np.load(path)["dots"]
            m = pd.read_csv(TABLES / f"saved_curves_{src}_{short}.csv")
            m = m[m.metric == "optimism"].set_index(["arm", "at"]).value
            rng = np.random.default_rng(20261222)
            pick = rng.integers(0, dots.shape[1], (3999, dots.shape[1]))
            for a, (arm, own) in enumerate((("incumbent", 1), ("midnight", 16))):
                seen = np.array([m[arm, t] for t in range(-1, 16)])
                for kind, label in enumerate(("scaled", "plain")):
                    z = dots[a, :, :, kind]
                    boot = z[pick].mean(1)
                    boot = 100 * boot / boot[:, [own]]
                    share = 100 * z.mean(0) / z.mean(0)[own]
                    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
                    for t in range(17):
                        rows.append([name, src, arm, label, t - 1, share[t], lo[t], hi[t], 100 * seen[t] / seen[own]])
    d = pd.DataFrame(rows, columns=["model", "src", "arm", "kind", "at", "predicted", "lo", "hi", "measured"])
    d.to_csv(TABLES / "similarity.csv", index=False, float_format="%.6g")
    for key, q in d.groupby(["kind", "model", "src", "arm"]):
        own = 0 if key[3] == "incumbent" else 15
        v = q[q["at"] != own]
        print(*key, f"correlation {v.predicted.corr(v.measured):.2f} mean absolute error {np.abs(v.predicted - v.measured).mean():.1f}",
              "predicted", v.predicted.round().astype(int).tolist(), "measured", v.measured.round().astype(int).tolist())


if __name__ == "__main__":
    main()
