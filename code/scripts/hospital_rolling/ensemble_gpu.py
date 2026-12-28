"""One conditional distribution per weather member, independent site-member groups."""

import os, shutil, time, fcntl
import numpy as np
from frozen import SPECS, inputs, setup, get_model
from grid import save, H
from ensemble_paths import KEYS, OFFSET, meta, replace, directory
from ensemble_source import WX, DAYS
from foundation import native_levels


def predict(m, key, a, x, z, u, check=False):
    import torch

    family, ctx, _, group = SPECS[key]
    assert group == "local"
    c = x.shape[1]
    n = len(x)
    agg = None
    with torch.inference_mode():
        if family != "chronos2":
            xx = torch.as_tensor(x.reshape(-1, x.shape[-1]), device="cuda")
            zz = torch.as_tensor(z.reshape(-1, H), device="cuda")
            ids = torch.arange(n, device="cuda").repeat_interleave(c)
            states, embed = m.model.encode(
                context=xx,
                group_ids=ids,
                future_covariates=zz,
                num_output_patches=H // 16,
                num_output_positions=H // 16,
            )
            d = (torch.arange(H, device="cuda") - ((-u) % 48)) // 48
            mask = d[None, :] == torch.arange(7, device="cuda")[:, None]
            out = m.model.decode(states, embed, mask.expand(len(xx), 7, -1))
            pred = out.quantile_preds[::c].float().transpose(1, 2)
            result = pred.cpu().numpy().copy()
            agg = out.aggregate_preds[::c].float().cpu().numpy().copy()
            if check:
                other = m._predict_step(xx, ids, zz, H // 16)
                torch.testing.assert_close(pred, other[::c].transpose(1, 2), atol=2e-4, rtol=3e-5)
                print("native check passed", key, "shape", result.shape, agg.shape, flush=True)
        else:
            items = [
                dict(
                    target=xx[0],
                    past_covariates=dict(zip(a["fields"], xx[1:])),
                    future_covariates=dict(zip(a["fields"], zz[1:])),
                )
                for xx, zz in zip(x, z)
            ]
            pred, _ = m.predict_quantiles(
                items,
                prediction_length=H,
                context_length=ctx,
                batch_size=max(128, n * c),
                quantile_levels=list(m.quantiles),
                cross_learning=False,
            )
            result = np.stack([r[0].float().cpu().numpy() for r in pred])
    for q in (result, agg):
        if q is None:
            continue
        assert np.isfinite(q).all()
        q.sort(axis=-1)
        np.maximum(q, 0, out=q)
    return result, agg


def queue(a, key):
    # Chronological within each span. Compare both operational models on common dates first.
    start = int(meta("aifs")["days"][0])
    with np.load(WX / "aifs/temp_fit.npz") as f:
        warm = start + int(f["warm"])
    for off in OFFSET:
        anchors = a["anchors"]
        runs = a["runs"][anchors + off]
        for ix in [runs >= warm, (runs >= start) & (runs < warm), runs < start]:
            for b in anchors[ix]:
                b = int(b)
                for name in ["ifs", "aifs", "hindcast"]:
                    run = a["runs"][b + off]
                    if name == "aifs" and run < start:
                        continue
                    for mode in ("ecc", "raw"):
                        if mode == "ecc" and name == "aifs" and run < warm:
                            continue
                        yield name, mode, off, b


def run(key, off, smoke=False):
    a = setup(key)
    family = SPECS[key][0]
    m = None
    for name, mode, offset, b in queue(a, key):
        if off != offset:
            continue
        folder = directory(key, name, mode, off, b)
        if (folder / "scores.npz").exists() or (folder / "ready.npz").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (folder / "scores.npz").exists() or (folder / "ready.npz").exists():
                continue
            if shutil.disk_usage(WX).free < 36 * 2**30:
                raise OSError("Disk reserve")
            if m is None:
                m = get_model(family)
                p = np.array(m.quantiles)
                np.testing.assert_array_equal(p, native_levels(family))
            tic = time.monotonic()
            u = b + off
            x, z, g, _ = inputs(a, key, u)
            future, horizon = replace(a, z, u, name, mode)
            nm = future.shape[1]
            print("start", key, off, b, DAYS[a["runs"][u]], name, mode, nm, horizon, flush=True)
            assert np.isfinite(x[:, 0]).any(1).all()
            batch = max(1, 48 // x.shape[1])
            for i in range(len(x)):
                target = folder / f"m{i:02d}.npz"
                if target.exists():
                    continue
                q = []
                ag = []
                for j in range(0, nm, batch):
                    f = future[i, j : j + batch]
                    xx = np.repeat(x[i : i + 1], len(f), axis=0)
                    o, d = predict(m, key, a, xx, f, u, check=i == j == 0)
                    q.append(o[:, :horizon])
                    if d is not None:
                        ag.append(d)
                save(
                    target,
                    q=np.concatenate(q),
                    p=p,
                    origin=u,
                    **(dict(daily=np.concatenate(ag)) if ag else {}),
                )
                if i % 10 == 0 or i == len(x) - 1:
                    print(
                        "sites",
                        i + 1,
                        len(x),
                        "seconds",
                        round(time.monotonic() - tic, 1),
                        flush=True,
                    )
                if smoke:
                    return
            save(
                folder / "ready.npz",
                p=p,
                origin=u,
                anchor=b,
                offset=off,
                horizon=horizon,
                n=len(x),
                m=nm,
                split=a["split"],
                run=a["runs"][u],
            )
            # Bound unfinished local work even if the scorer is down.
            while sum(1 for _ in (WX / "demand").glob("*/*/*/*/ready.npz")) >= 4:
                time.sleep(20)


def main():
    import torch

    if os.getenv("SENSE_PATH_LANE") != "1" or torch.cuda.device_count() != 1:
        raise RuntimeError("use guarded lane")
    torch.set_num_threads(1)
    while not (WX / "aifs/temp_fit.npz").is_file():
        time.sleep(5)
    for off in OFFSET:
        for key in KEYS:
            run(key, off)


if __name__ == "__main__":
    os.umask(0o077)
    main()
