"""Clinical group against random sites in the same number, and similar sites against random ones; fortnights and trusts resampled together.

python group_transfer_check.py          writes group_transfer_check.csv
"""

import numpy as np
import pandas as pd
from response import frame
from rich_results import weights
from scenario_base import GROUPS, HOME, PRIVATE, panel

PAIRS = [
    ("acute", "random11"),
    ("inpatient", "random26"),
    ("clinical", "random26"),
    ("shape15", "random15"),
    ("eric15", "random15"),
    ("near15", "random15"),
    ("far15", "random15"),
    ("shape15", "all"),
    ("eric15", "all"),
    ("near15", "all"),
    ("random15", "all"),
    ("far15", "all"),
    ("acute", "all"),
    ("inpatient", "all"),
    ("clinical", "all"),
    ("random11", "all"),
    ("random26", "all"),
]


def main():
    a = panel()
    with np.load(PRIVATE / "group_transfer.npz") as z:
        keys, score, issues = [k.split("|")[0] for k in z["keys"]], z["crps"], z["issues"]
    f, w = frame(a), weights()
    block = f["block"][np.searchsorted(a["anchors"], issues)].reshape(len(issues), -1)[:, 0]
    service, trust = np.asarray(a["service"]), pd.factorize(a["trust"])[0]
    mean = {
        k: np.nanmean(score[[i for i, q in enumerate(keys) if q == k]], 0)
        for k in dict.fromkeys(keys)
    }
    rng, rows = np.random.default_rng(3), []
    pick = rng.multinomial(
        trust.max() + 1, np.ones(trust.max() + 1) / (trust.max() + 1), w.shape[0]
    )  # trusts for each draw
    for one, two in PAIRS:
        d = mean[one] - mean[two]
        ok = np.isfinite(d)
        s, n = np.where(ok, d, 0).sum(-1), ok.sum(-1)
        S, C = (
            np.stack([v[block == b].sum(0) for b in range(w.shape[1])]) for v in (s, n)
        )  # [fortnight, site]
        for g in (-1, 0, 1, 2):
            k = (service == g) | (g < 0)
            u = pick[:, trust] * k
            top, low = ((w @ v * u).sum(1) for v in (S, C))
            boot = top[low > 0] / low[low > 0]
            rows.append(
                (
                    one,
                    two,
                    "All sites" if g < 0 else GROUPS[g],
                    S[:, k].sum() / C[:, k].sum(),
                    *np.percentile(boot, [2.5, 97.5]),
                    int(k.sum()),
                    len(np.unique(trust[k])),
                )
            )
    t = pd.DataFrame(
        rows, columns=["trained", "against", "group", "difference", "lo", "hi", "sites", "trusts"]
    )
    t.to_csv(HOME / "group_transfer_check.csv", index=False)
    print(
        t.assign(
            v=[
                f"{x:.2f} [{lo:.2f}, {hi:.2f}]"
                for x, lo, hi in zip(t.difference, t.lo, t.hi, strict=False)
            ]
        )
        .pivot(index=["trained", "against"], columns="group", values="v")
        .to_string()
    )


if __name__ == "__main__":
    main()
