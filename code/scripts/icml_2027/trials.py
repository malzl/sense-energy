"""Define intervention windows for the evaluation without using prediction scores."""

import numpy as np
import pandas as pd
import torch
from experiments import panel, valid
from split import FIRST, LAST, OLD, build, digest, reserved, sha

CASE_DIGEST = "386e62e9ff7b1825bfad312ef3cfc69b9858a3411de7e859bac8687850cdcb0e"
GHCN_DIGEST = "4758d5b8e65c94f93d02cdb0815c58f4eb42ac86625d59f4dec0ea72b439dc79"
SALT = "icml27-period-offset-v1"


def trial_rows(source, t, j, ok, gap, transfer, first):
    """Choose one scheduled date in 28, staggered independently of the outcomes.

    A pair occupies 14 days between issue dates, 7 history days on the
    earlier window, 15 extra half hours and one scored day. No two pairs at
    the same site overlap.
    """
    offsets = np.array([int(sha(f"{SALT},{source},{s}"), 16) % 28 for s in range(ok.shape[1])])
    assert np.all(t >= 14)
    grid = ((t - first) % 28) == offsets[j]
    eligible = ok[t - 14, j] & gap[t, j] & gap[t - 14, j]
    picked = grid & eligible
    train = picked & ~transfer[j]
    external = picked & transfer[j]
    for k in set(j[picked]):
        assert np.all(np.diff(t[picked & (j == k)]) >= 28)
    return train, external, grid


def sense_key(day, j, transfer):
    return sha(
        "".join(
            f"{d.date().isoformat()},{site},1,{int(transfer[site])}\n"
            for d, site in zip(day, j, strict=True)
        )
    )


def sense_inventory():
    roster = pd.read_csv(OLD / "roster.csv", usecols=["j", "site", "trust"]).sort_values("j")
    ledger = pd.read_parquet(
        OLD / "cases/d01.parquet",
        columns=["day", "j", "site", "eligible", "observed", "clock_change"],
    )
    _, case = build(roster, ledger)
    assert digest(case) == CASE_DIGEST
    transfer = reserved(roster.trust)
    dates = pd.date_range(FIRST, LAST)
    t = dates.get_indexer(case.day)
    j = case.j.to_numpy()
    print("SENSE calendar", sense_key(dates[t], j, transfer), len(t))
    # No demand values. Record dates assigned to every eligible scheduled site.
    offsets = np.array([int(sha(f"{SALT},sense,{s}"), 16) % 28 for s in range(77)])
    sel = (t % 28) == offsets[j]
    print(
        "Eligible indexed schedule",
        sense_key(dates[t[sel]], j[sel], transfer),
        int(sel.sum()),
        int(transfer[j[sel]].sum()),
    )


def make(source, final):
    if source == "noaa":
        from noaa import cases, load

        values, g = load()
        ptr, j = cases(values)
        key = sha("".join(f"{i},{k}\n" for i, k in zip(ptr, j, strict=True)))
        assert key == GHCN_DIGEST
        z = values[ptr[:, None] + np.arange(-336, 63), j[:, None]]
        # NOAA's original availability check used the contiguous disjoint
        # window. Retain the same 201 cases by using that control here.
        p = values[ptr[:, None] + np.arange(-336, 63) - 399, j[:, None]]
        return dict(
            day=ptr // 48,
            series=j,
            groups=g[j],
            train=np.ones(len(ptr), bool),
            transfer=np.zeros(len(ptr), bool),
            grid=np.ones(len(ptr), bool),
            scale=np.ones(len(ptr)),
            x=z,
            prior=p,
            hash=key,
        )
    if source == "sense" and final:
        from experiments import CLOCK
        from raw_sense import load

        dates, y, roster = load()
        y = y.astype(float)
        first = pd.Timestamp(FIRST)
        active = ~dates.isin(pd.to_datetime(CLOCK))
        g = pd.factorize(roster.trust, sort=True)[0]
    else:
        dates, y, g, active, first = panel(source, final=final, raw=final)
    h = y.shape[-1]
    assert h == 48
    gap = np.zeros(y.shape[:2], dtype=bool)
    gap[1:] = np.isfinite(y[:-1, :, -15:]).all(2)
    ok = np.stack([valid(v, active) for v in y.transpose(1, 0, 2)], axis=1)
    start = dates.get_loc(first)
    t, j = np.where(ok & (np.arange(len(dates))[:, None] >= start))
    if source == "sense":
        transfer = reserved(roster.trust) if final else np.zeros(len(g), bool)
    else:
        transfer = np.arange(len(g)) >= 64
    key = sense_key(dates[t], j, transfer)
    if final and source == "sense":
        assert key == CASE_DIGEST
    train, extra, grid = trial_rows(source, t, j, ok, gap, transfer, start)
    scale = np.nanmean(y[: start - 1], axis=(0, 2))
    assert np.isfinite(scale).all() and (scale > 0).all()
    z = y.transpose(1, 0, 2).reshape(y.shape[1], -1)
    ix = t[:, None] * 48 - 15 + np.arange(-336, 63)
    current = z[j[:, None], ix]
    prior = z[j[:, None], ix - 672]
    assert np.isfinite(current[:, -48:]).all()
    return dict(
        day=t,
        series=j,
        groups=g[j],
        train=train,
        transfer=extra,
        grid=grid,
        scale=scale[j],
        x=current,
        prior=prior,
        hash=key,
    )


def bank(data, which):
    from origins import expand

    t = torch.tensor(data["x"][which], dtype=torch.float32)
    p = torch.tensor(data["prior"][which], dtype=torch.float32)
    for value in (t, p):
        assert torch.isfinite(value[:, 336:]).all()
        assert (torch.isfinite(value[:, :336]).sum(1) >= 269).all()
    raw = torch.stack([expand(v, i) for i in [0, 15] for v in (p, t)], dim=1)
    assert torch.all(torch.isfinite(raw[:, :, 351:]).sum(-1) == 48)
    return raw, t


if __name__ == "__main__":
    sense_inventory()
    for source in ["sense", "uci"]:
        dev = make(source, False)
        take = dev["train"]
        bank(dev, take)
        print(
            source,
            "dev",
            len(take),
            take.sum(),
            len(set(dev["series"][take])),
            len(set(dev["day"][take])),
        )
