"""Hierarchy of the metered sample: meters, sites, trusts, NHS regions and all sites together.

Sites: readings for at least 93% of the half-hours in the validation and in the test period (67 of 77 sites, 96% of the
demand). Gaps are never filled in the observations, and a sum counts only when every meter below it has a reading. With
all 77 sites, the total would be observed in only 12% of the test half-hours; with the 67 sites it is 60%.

A node with the same meters as a node below it is the same series and is kept once (at the lowest level). ``levels``
gives, for every level, the nodes that add up to the total, so single-meter sites appear in "meter" and in "site".
Temperature and the other weather forecasts of a node are means over its sites, weighted with the mean demand of the
estimation period.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
for p in ("hospital_rolling", "hospital_forecast_v2"):
    sys.path.insert(0, str(ROOT / "code/scripts" / p))

from grid import H, load  # noqa: E402

HOME = ROOT / "results/experiments/clinical_review/profiles/scenarios"
RAM = Path("/dev/shm/sense-extremes-1018/hierarchy")
LEVELS = ["meter", "site", "trust", "region", "total"]
HOURS, SHARE = 336, 0.93


def hierarchy(a=None):
    """Summing matrix of the unique nodes and everything that a forecast model needs for them."""
    a = a or load("main")
    n = load("nodes")
    label, s = n["labels"], n["s"].astype(float)
    val, end, test, stop = a["split"][2:]
    seen = np.isfinite(a["y"])
    use = (seen[val:end].mean(0) >= SHARE) & (seen[test:stop].mean(0) >= SHARE)
    to_site = s[label == "site"]  # site by meter
    meters = np.flatnonzero(to_site[use].sum(0) > 0)
    member = {"meter": np.eye(len(meters)), "site": to_site[use][:, meters]}
    for level in ("trust", "region"):
        g = a[level][use]
        member[level] = np.stack([member["site"][g == k].sum(0) for k in np.unique(g)])
    member["total"] = np.ones((1, len(meters)))
    rows, levels, kind = [], {}, []
    for level in LEVELS:
        ids = []
        for r in member[level]:
            same = [i for i, x in enumerate(rows) if np.array_equal(x, r)]
            if not same:
                rows.append(r)
                kind.append(level)
                same = [len(rows) - 1]
            ids.append(same[0])
        levels[level] = np.array(ids)
        np.testing.assert_array_equal(np.stack(rows)[ids].sum(0), 1)
    S = np.stack(rows).astype("f")
    y0, h0 = n["y"][:, : to_site.shape[1]][:, meters], n["hist"][:, : to_site.shape[1]][:, meters]
    y = np.nan_to_num(y0) @ S.T
    y[(~np.isfinite(y0)).astype("f") @ S.T > 0] = np.nan
    hist = h0 @ S.T
    tr, te = a["split"][:2]
    scale = np.nanmean(y[tr:te].astype(float), axis=0)
    # Weather: weights of the sites within each node.
    sites = np.flatnonzero(use)
    part = (S @ to_site[:, meters].T > 0)[:, sites]
    w = part * a["scale"][sites]
    W = np.zeros((len(S), 77), "f")
    W[:, sites] = w / w.sum(1, keepdims=True)
    # The site with the same meters, or -1: its published forecast is also the forecast of the node.
    whole = to_site[:, meters]
    twin = np.array([next((j for j in sites if np.array_equal(whole[j], r)), -1) for r in S])
    # The comparison fills gaps in the history of a site after adding its meters, so use exactly that history.
    hist[:, twin >= 0] = a["hist"][:, twin[twin >= 0]]
    return dict(
        S=S,
        y=y.astype("f"),
        hist=hist.astype("f"),
        scale=scale.astype("f"),
        W=W,
        levels=levels,
        kind=np.array(kind),
        sites=sites,
        twin=twin,
        base=a,
    )


def expand(a, h):
    """The panel of the 77 sites, rewritten for the nodes: readings, eligibility and weather."""
    n = len(h["S"])
    b = dict(a, y=h["y"], hist=h["hist"], scale=h["scale"])
    count = np.vstack([np.zeros((1, n), np.int32), np.isfinite(h["y"]).cumsum(0, dtype=np.int32)])
    ok = np.zeros_like(h["y"], bool)
    ok[336:] = (count[336:-1] - count[:-337] >= 269) & (count[336:-1] - count[288:-49] > 0)
    b["ok"] = ok
    b["start"] = np.isfinite(h["y"]).argmax(0)
    for k in ("trust", "region", "cluster", "service", "coords", "chp", "area"):
        b.pop(k, None)
    if "cov" in a:
        b["cov"] = {k: np.einsum("nj,rjs->rns", h["W"], v).astype("f") for k, v in a["cov"].items()}
        b["past"] = {
            k: (v[:, :1].repeat(n, 1) if k == "holiday" else (v @ h["W"].T)).astype("f")
            for k, v in a["past"].items()
        }
    return b


def issues(a, first, last):
    """Daily 16:30 issues of a period, as the comparison chooses them."""
    b = np.arange(first - 15, last - 47, 48)
    return b[a["clock"][b + 47] == a["clock"][b - 1]]


if __name__ == "__main__":
    h = hierarchy()
    a = h["base"]
    print(
        "nodes",
        len(h["S"]),
        {k: int((h["kind"] == k).sum()) for k in LEVELS},
        "members",
        {k: len(v) for k, v in h["levels"].items()},
    )
    print(
        "sites",
        len(h["sites"]),
        "same as a site",
        int((h["twin"] >= 0).sum()),
        "new series",
        int((h["twin"] < 0).sum()),
    )
    val, end, test, stop = a["split"][2:]
    for k, v in h["levels"].items():
        print(
            k,
            "observed in test",
            np.isfinite(h["y"][test:stop][:, v]).mean().round(3),
            "validation",
            np.isfinite(h["y"][val:end][:, v]).mean().round(3),
        )
    j = h["twin"] >= 0
    np.testing.assert_allclose(h["y"][:, j], a["y"][:, h["twin"][j]], rtol=1e-5, atol=1e-3)
    print("validation issues", len(issues(a, val, end)), "horizon", H)
