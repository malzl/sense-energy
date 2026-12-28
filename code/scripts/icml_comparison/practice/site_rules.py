"""Paired intervals between the rules that choose a forecast origin per site. Aggregates only.

Rules: in-sample losses, held-out losses, the later origin everywhere, the earlier origin everywhere.
Same fitted models, later dates and weights as Table "decisions" of the paper.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "code/scripts/icml_comparison" / d) for d in ("recall", "overlap")]
import forecast_transfer as ft  # noqa: E402
from application import weights  # noqa: E402
from transfer_groups import grouped, losses  # noqa: E402

PAIRS = [("held", "in"), ("held", "all"), ("in", "all"), ("best", "held"), ("best", "all")]


def main(src):
    _, _, j, _, _ = ft.ordered(src)
    _, jf, _, cluster, day = ft.later(src)
    ids, index = np.unique(jf, return_inverse=True)
    base = losses(src, "incumbent", ft.REPEATS)
    fut = base["future"]
    rule = {}
    for name, k in (("in", "train"), ("held", "test")):
        m = grouped(j.repeat(2), base[k])[1:]
        rule[name] = m[:, 1] < m[:, 0]
    m = grouped(jf, fut)[1:]
    rule |= {"all": np.ones(len(ids), bool), "none": np.zeros(len(ids), bool), "best": m[:, 1] < m[:, 0]}
    v = np.column_stack([np.where(r[index], fut[:, 1], fut[:, 0]) for r in rule.values()])
    z = np.vstack([v.mean(0), weights(cluster, day, v)])
    cut = dict(zip(rule, 100 * (1 - z / z[:, [list(rule).index("none")]]).T, strict=True))
    rows = [[src, k, "", int(rule[k].sum()), c[0], *np.percentile(c[1:], [2.5, 97.5])] for k, c in cut.items()]
    for a, b in PAIRS:
        c = cut[a] - cut[b]
        rows.append([src, a, b, int((rule[a] != rule[b]).sum()), c[0], *np.percentile(c[1:], [2.5, 97.5])])
    d = pd.DataFrame(rows, columns=["src", "rule", "minus", "sites", "value", "lo", "hi"])
    d.to_csv(ROOT / f"results/experiments/icml_comparison/practice/tables/site_rules_{src}.csv", index=False)
    print(d.round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
