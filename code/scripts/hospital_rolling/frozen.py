"""Frozen rolling forecasts. A batch never mixes forecast origins in a group."""

import sys
import time

import numpy as np

# isort: split
from grid import HALF, PRIV, H, P, load
from stream import RAM

# isort: split
from foundation import load as get_model

SPECS = {
    "large": ("large", 32768, "none", "local"),
    "base": ("base", 32768, "none", "local"),
    "c2": ("chronos2", 8192, "none", "local"),
    "short": ("large", 672, "none", "local"),
    "medium": ("large", 8192, "none", "local"),
    "sixweeks": ("large", 2016, "none", "local"),
    "twelveweeks": ("large", 4032, "none", "local"),
    "flag": ("large", 32768, "flag", "local"),
    "normal": ("large", 32768, "normal", "local"),
    "temperature": ("large", 32768, "temperature", "local"),
    "solar": ("large", 32768, "solar", "local"),
    "rich": ("large", 32768, "rich", "local"),
    "delay": ("large", 32768, "delay", "local"),
}
for k in ["trust", "region", "cluster", "service", "all"]:
    SPECS[k] = ("large", 32768, "none", k)
for k in ["trust", "cluster", "service", "region"]:
    SPECS[k + "temp"] = ("large", 32768, "temperature", k)
for f in ["base", "chronos2"]:
    for k in ["flag", "temperature", "trust", "all", "solar"]:
        SPECS[f + k] = (
            f,
            8192 if f == "chronos2" else 32768,
            "none" if k in ["trust", "all"] else k,
            k if k in ["trust", "all"] else "local",
        )
for k in ["visit", "visits", "stale"]:
    SPECS[k] = ("large", 32768, k, "local")


def information(a, kind):
    if kind in ["none", "delay"]:
        return []
    out = ["holiday"]
    if kind == "normal":
        out.append("normal")
    if kind in ["temperature", "solar", "rich", "visit", "visits", "stale"]:
        out.append("temp")
    if kind in ["solar", "rich"]:
        out.append("sun_mean")
    if kind in ["rich"]:
        out += ["humidity_mean", "wind_mean", "rain_mean"]
    if kind in ["visits", "stale"]:
        out.append(kind)
    # prepare_inputs packs past-only covariates ahead of known-future covariates.
    return sorted(out, key=lambda name: (name not in ("visits", "stale"), name))


def setup(key):
    family, ctx, kind, grp = SPECS[key]
    visit = kind in ["visit", "visits", "stale"]
    a = load("visit" if visit else "main")
    a["start"] = np.isfinite(a["y"]).argmax(0)
    a["fields"] = information(a, kind)
    m = len(a["hist"])
    a["slotutc"] = (a["utc"] - a["wall"][0]) // HALF
    a["runs"] = (a["slotutc"] - 16) // 48
    a["cov"] = {}
    if set(a["fields"]) - {"holiday"}:
        filename = "visit_weather.npz" if visit else "main_weather.npz"
        wx = (RAM if (RAM / filename).exists() else PRIV) / filename
        with np.load(wx) as w:
            for k in a["fields"]:
                if k in w.files:
                    a["cov"][k] = w[k]
                if k == "normal":
                    import pandas as pd

                    v = w["temp"]
                    x = (
                        pd.DataFrame(v.reshape(len(v), -1))
                        .rolling(31, center=True, min_periods=1)
                        .mean()
                        .shift(365)
                        .to_numpy("f")
                    )
                    a["normal"] = x.reshape(v.shape)
    past = {}
    slots = np.arange(m)
    for k in a["fields"]:
        past[k] = values(a, k, slots, a["runs"])
    a["past"] = past
    return a


def values(a, k, ids, runs):
    ii = np.minimum(ids, len(a["wall"]) - 1)
    if k == "holiday":
        return np.broadcast_to(a["holiday"][ii, None], (len(ii), len(a["scale"])))
    if k in ["visits", "stale"]:
        # A past input row i is visible at i+1. At 16:30 (slot 33)
        # yesterday's count can first enter the history supplied to Chronos.
        index = (ii + 1 - 33) // 48 - 1 - 7 * int(k == "stale")
        return np.where((index >= 0)[:, None], a["visits"][index.clip(min=0)], np.nan)
    z = a["normal"] if k == "normal" else a["cov"][k]
    # Forecast inputs continue beyond the last meter reading. The 8-day
    # extension after 8 May contains no clock change or bank holiday.
    step = a["slotutc"][ii] + (ids - ii) - 48 * runs
    left, r = step // 12, (step + 11) // 12
    assert r.max() < z.shape[2]
    rr = np.maximum(0, runs)
    x = z[rr, :, r]
    if k not in ["sun_mean", "rain_mean"]:
        c = z[rr, :, left]
        x = c + (x - c) * (step % 12)[:, None] / 12
    x = np.where((runs < 0)[:, None], np.nan, x)
    return x.astype("f")


def inputs(a, key, u):
    _, ctx, kind, grp = SPECS[key]
    delay = 2 if kind == "delay" else 0
    start = max(u - delay - ctx, 0)
    slots = np.arange(u, u + H)
    future = []
    past = [a["hist"][start : u - delay]]
    for k in a["fields"]:
        past.append(a["past"][k][start:u])
        if k in ["visits", "stale"]:
            # Entire future footfall unknown. Give history only, never realised future visits.
            future.append(np.full((H, len(a["scale"])), np.nan, "f"))
        else:
            future.append(values(a, k, slots, np.full(H, a["runs"][u])))
    x = np.stack(past, axis=2).transpose(1, 2, 0).copy()
    x[:, 0, :][np.arange(start, u - delay)[None, :] < a["start"][:, None]] = np.nan
    length = H + delay
    z = np.full((len(x), len(past), length), np.nan, "f")
    if future:
        z[:, 1:, :] = np.stack(future, axis=2).transpose(1, 2, 0)
    groups = (
        np.arange(len(x)) if grp == "local" else np.zeros(len(x), int) if grp == "all" else a[grp]
    )
    return x, z, groups, delay


def batches(groups, maxn):
    ids = []
    for g in np.unique(groups):
        k = np.flatnonzero(groups == g)
        if ids and len(ids) + len(k) > maxn:
            yield np.array(ids)
            ids = []
        ids.extend(k)
    if ids:
        yield np.array(ids)


def infer(m, a, key, u, check=False, only=None, device="cuda"):
    import torch

    family, ctx, kind, group = SPECS[key]
    x, z, groups, delay = inputs(a, key, u)
    q = np.empty((len(x), H, len(m.quantiles)), "f")
    c3 = family != "chronos2"
    agg = np.empty((len(x), 7, 3, len(m.quantiles)), "f") if c3 else None
    if c3:
        np.testing.assert_array_equal(m.quantiles, P)
    # Some meters had yet to start in early 2023. No synthetic observations
    # or forecasts for those meters. Comparisons use issue-time eligibility.
    active = np.isfinite(x[:, 0]).any(1)
    if only is not None:
        assert group == "local" and active[only].all()
        active &= np.isin(np.arange(len(x)), only)
    if not active.all():
        assert group == "local"
        if only is None:
            assert not a["ok"][u, ~active].any()
        q[~active] = np.nan
        if agg is not None:
            agg[~active] = np.nan
    # The smoothed previous-year temperature control is unavailable in
    # the first year. Omit the missing series instead of imputing a year.
    if kind == "normal" and not np.isfinite(z[:, 2]).any():
        assert a["fields"] == ["holiday", "normal"]
        x, z = x[:, :2], z[:, :2]
        a = dict(a, fields=["holiday"])
    for ix in batches(groups, 1 if group != "local" else max(1, 32 // x.shape[1])):
        ix = ix[active[ix]]
        if not len(ix):
            continue
        x1, z1 = x[ix], z[ix]
        with torch.inference_mode():
            if c3:
                xx = torch.as_tensor(x1.reshape(-1, x.shape[-1]), device=device)
                nz = int(np.ceil(z1.shape[-1] / 16))
                zz = torch.as_tensor(z1.reshape(-1, z1.shape[-1]), device=device)
                zz = torch.nn.functional.pad(zz, (0, 16 * nz - zz.shape[1]), value=torch.nan)
                ids = None
                if x.shape[1] > 1 or group != "local":
                    ids = torch.as_tensor(
                        np.repeat(groups[ix] - groups[ix].min(), x.shape[1]), device=device
                    )
                states, embed = m.model.encode(
                    context=xx,
                    group_ids=ids,
                    future_covariates=zz,
                    num_output_patches=nz,
                    num_output_positions=nz,
                )
                # The next seven complete local dates, not seven rolling 24-hour maxima.
                offset = (-u) % 48 + delay
                idx = (torch.arange(nz * 16, device=device) - offset) // 48
                mask = idx[None, :] == torch.arange(7, device=device)[:, None]
                assert (mask.sum(-1) == 48).all()
                out = m.model.decode(states, embed, mask.expand(len(xx), 7, -1))
                pred = out.quantile_preds[:: x.shape[1]].float().transpose(1, 2)
                agg[ix] = out.aggregate_preds[:: x.shape[1]].float().cpu().numpy()
                if check:
                    other = m._predict_step(xx, ids, zz, nz)
                    torch.testing.assert_close(
                        pred, other[:: x.shape[1]].transpose(1, 2), atol=2e-4, rtol=3e-5
                    )
                q[ix] = pred[:, delay : delay + H].cpu().numpy()
            if not c3 or check:
                for g in np.unique(groups[ix]) if group != "local" else [None]:
                    idx = ix[groups[ix] == g] if g is not None else ix
                    items = []
                    for j in idx:
                        if not a["fields"]:
                            items.append(x[j, 0])
                        else:
                            pc = {k: x[j, i + 1] for i, k in enumerate(a["fields"])}
                            fc = {
                                k: z[j, i + 1]
                                for i, k in enumerate(a["fields"])
                                if k not in ["visits", "stale"]
                            }
                            items.append(
                                dict(target=x[j, 0], past_covariates=pc, future_covariates=fc)
                            )
                    kwargs = (
                        dict(
                            symmetric_averaging=False,
                            trend_differencing=False,
                            context_upsampling=False,
                        )
                        if c3
                        else {}
                    )
                    y, _ = m.predict_quantiles(
                        items,
                        prediction_length=H + delay,
                        context_length=ctx,
                        batch_size=max(128, len(idx) * x.shape[1]),
                        quantile_levels=list(m.quantiles),
                        cross_learning=g is not None,
                        **kwargs,
                    )
                    arr = np.stack([r[0].float().cpu().numpy() for r in y])[:, delay:]
                    if not c3:
                        q[idx] = arr
                    else:
                        err = np.abs(np.maximum(q[idx], 0) - arr)
                        print("API check", key, "max", err.max(), "mean", err.mean(), flush=True)
                        assert err.mean() < 0.0001 * np.mean(a["scale"][idx])
                check = False
    if not np.isfinite(q[active]).all():
        raise ValueError(f"{key} nonfinite")
    q.sort(axis=-1)
    np.maximum(q, 0, out=q)
    if agg is not None:
        assert np.isfinite(agg[active]).all()
        agg.sort(axis=-1)
        np.maximum(agg, 0, out=agg)
    return q, agg


def smoke(keys):
    import torch

    torch.set_num_threads(1)
    family = None
    for key in keys:
        a = setup(key)
        if family != SPECS[key][0]:
            family = SPECS[key][0]
            m = get_model(family)
        tic = time.time()
        q, agg = infer(m, a, key, int(a["anchors"][2]), True)
        print(
            "PASS",
            key,
            q.shape,
            None if agg is None else agg.shape,
            round(time.time() - tic, 1),
            round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "GiB",
            flush=True,
        )


if __name__ == "__main__":
    smoke(sys.argv[1:])
