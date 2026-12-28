"""Build aligned 24-hour targets at nested sampling intervals from one native grid."""

import argparse
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

PILOTS = Path(__file__).resolve().parents[2] / "icml_path_pilots"
sys.path.insert(0, str(PILOTS))
from panel import CLINICAL, eligible  # noqa: E402
from pathfm_matched import digest, save  # noqa: E402

ROOT = PILOTS.parents[2] / "results/experiments/icml_comparison/resolution"
PUBLIC = {
    "loop": "LOOP_SEATTLE_5T",
    "redset": "redset_5T",
    "ett": "ETT_15T",
    "solar": "solar_with_weather_15T",
    "entsoe": "entsoe_15T",
    "kdd": "kdd_cup_2022_30T",
}
INTERVALS = (60, 30, 15, 5)


def public_cases(repo, source):
    from pathfm_stream import tasks, windows

    name = PUBLIC[source]
    stream, cfg = tasks(repo)[name]
    native = int(name.split("_")[-1][:-1])
    d = 1440 // native
    cap = (8192 // d) * d
    assert cfg["horizon"] >= d
    pieces = []
    for batch in windows(repo, cfg, batch_size=128, history=cap):
        x = batch["ctx"]
        rows, dims, t = x.shape
        if t < cap:
            x = np.pad(x, ((0, 0), (0, 0), (cap - t, 0)), constant_values=np.nan)
        pieces.append(
            dict(
                ctx=x.reshape(-1, cap),
                y=batch["y"][:, :d, :].transpose(0, 2, 1).reshape(-1, d),
                item=np.repeat(batch["ids"], dims),
                window=np.full(rows * dims, batch["window"], int),
                dim=np.tile(np.arange(dims), rows),
                lengths=np.repeat(batch["lengths"], dims),
                se=batch["se"].reshape(-1),
            )
        )
    a = {key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]}
    full = a.pop("lengths") >= cap
    finite_y = np.isfinite(a["y"]).all(1)
    finite_x = np.isfinite(a["ctx"][:, -1])
    scale = np.isfinite(a["se"]) & (a["se"] > 0)
    ok = full & finite_y & finite_x & scale
    # Balance the sample over original windows and targets without ranking by outcome.
    per_stratum = max(1, 200 // (cfg["num_windows"] * dims))
    rng = np.random.default_rng([729, stream])
    selected = []
    for w in range(cfg["num_windows"]):
        for dim in range(dims):
            ids = np.flatnonzero(ok & (a["window"] == w) & (a["dim"] == dim))
            assert len(ids) > 0
            selected.extend(rng.choice(ids, size=min(len(ids), per_stratum), replace=False))
    ids = np.sort(selected)
    assert len(ids) <= 200 and len(np.unique(ids)) == len(ids)
    result = {k: v[ids] for k, v in a.items()}
    result.update(ids=ids, gap=0, block=result["window"])
    info = dict(
        name=name,
        stream=stream,
        eligible=int(ok.sum()),
        raw=len(ok),
        short_history=int((~full).sum()),
        invalid_final=int((~finite_x).sum()),
        incomplete_target=int((~finite_y).sum()),
        invalid_scale=int((~scale).sum()),
        dimensions=batch["targets"],
        target_steps=d,
        native=native,
    )
    return result, info


def clinical_cases():
    cases, obs, ids, _ = eligible(all_cases=True)
    roster = pd.read_csv(CLINICAL / "roster.csv").set_index("j")
    assert cases.index.equals(pd.RangeIndex(len(cases)))
    raw = len(ids)
    ids = ids[~cases.clock_change.to_numpy()[ids]]
    j_all = cases.j.to_numpy(int)
    selected = []
    for site in sorted(roster.index):
        group = ids[j_all[ids] == site]
        group = group[np.argsort(cases["first"].to_numpy()[group])]
        assert len(group) >= 11
        selected.extend(group[np.linspace(0, len(group) - 1, 11).round().astype(int)])
    selected = np.asarray(selected)
    selected = selected[np.lexsort((j_all[selected], cases["first"].to_numpy()[selected]))]
    assert len(selected) == 847 and len(np.unique(selected)) == len(selected)
    c = cases.iloc[selected]
    j = j_all[selected]
    assert len(np.unique(j)) == 77
    # The 15:30 slot ends at 16:00. Both sampled grids end with this observation.
    final = c["last"].to_numpy(int) - 1
    assert (c["first"].to_numpy() - final == 17).all()
    t = final[:, None] + np.arange(-8159, 1)
    with np.load(CLINICAL / "panel.npz") as panel:
        assert (panel["slot"][final] == 31).all()
        assert (panel["slot"][c["first"].to_numpy()] == 0).all()
        raw_y = panel["y"]
        assert (t[:, 0] >= np.isfinite(raw_y).argmax(0)[j]).all()
        ctx = panel["hist"][t, j[:, None]]
        observed = np.isfinite(raw_y[t, j[:, None]])
    assert np.isfinite(ctx).all() and np.isfinite(obs[selected]).all()
    trust = pd.factorize(roster.trust)[0][j]
    assert len(np.unique(trust)) == 18
    day = (c.day - c.day.min()).dt.days.to_numpy(int)
    block = day // 14
    a = dict(
        ctx=ctx,
        y=obs[selected].astype(float),
        gap=16,
        ids=selected,
        item=j,
        dim=np.zeros_like(j),
        window=block,
        se=roster.scale_kwh.to_numpy()[j],
        j=j,
        trust=trust,
        block=block,
        day=day,
    )
    info = dict(
        name="sense",
        stream=100,
        eligible=len(ids),
        raw=raw,
        clock_change=raw - len(ids),
        raw_context_missing=float((~observed).mean()),
        target_steps=48,
        native=30,
    )
    return a, info


def store(root, source, a, info):
    data = root / "data"
    data.mkdir(mode=0o700, parents=True, exist_ok=True)
    x, y, gap = a["ctx"], a["y"], a["gap"]
    info.update(selected=len(x), history_days=x.shape[1] // info["target_steps"], grids={})
    for minutes in INTERVALS:
        native = info["native"]
        if minutes % native:
            continue
        stride = minutes // native
        h = 1440 // minutes
        assert x.shape[1] % stride == y.shape[1] % stride == gap % stride == 0
        ctx = np.ascontiguousarray(x[:, stride - 1 :: stride])
        target = np.ascontiguousarray(y[:, stride - 1 :: stride])
        assert ctx.shape[1] == info["history_days"] * h
        assert target.shape == (len(ctx), h)
        assert np.isfinite(ctx[:, -1]).all() and np.isfinite(target).all()
        assert (a["se"] > 0).all() and np.isfinite(a["se"]).all()
        np.testing.assert_array_equal(x[:, -1], ctx[:, -1])
        np.testing.assert_array_equal(y[:, -1], target[:, -1])
        tau = np.nanmax(ctx[:, -h:], axis=1).astype(float)
        arrays = dict(
            a,
            ctx=ctx,
            y=target,
            tau=tau,
            gap=gap // stride,
            minutes=minutes,
            horizon=h,
            native=native,
            seasonality=h,
        )
        key = f"{source}_{minutes}m"
        path = data / (key + ".npz")
        with NamedTemporaryFile(dir=data, delete=False) as tmp:
            np.savez(tmp, **arrays)
        os.replace(tmp.name, path)
        info["grids"][key] = dict(
            sha256=digest(path),
            minutes=minutes,
            gap=gap // stride,
            horizon=h,
            steps=ctx.shape[1],
            missing=float((~np.isfinite(ctx)).mean()),
            constant=int((np.nanstd(ctx, axis=1) == 0).sum()),
        )
        print(key, ctx.shape, target.shape, gap // stride, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    meta = {}
    for source in [*PUBLIC, "sense"]:
        a, info = clinical_cases() if source == "sense" else public_cases(args.repo, source)
        store(ROOT, source, a, info)
        meta[source] = info
    assert sum(len(v["grids"]) for v in meta.values()) == 21
    save(ROOT / "alignment.json", meta)


if __name__ == "__main__":
    main()
