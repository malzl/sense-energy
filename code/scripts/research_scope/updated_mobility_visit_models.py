"""National zero-shot daily footfall probes on the same forward site-days as the ridge."""

import argparse
import sys

import numpy as np
import pandas as pd
from mobility_overlap_footfall import visit_lags
from updated_mobility import DATES, OUT, PROJECT_ROOT, calendar, source


def chronos_medians(model, ctx, cov):
    """One independent target per venue/issue, with identical past and future features to the other families."""
    import torch

    length = ctx.shape[-1]
    horizon = cov.shape[-1] - length
    n, channels, _ = cov.shape
    past = torch.from_numpy(np.concatenate([ctx[:, None, :], cov[:, :, :length]], axis=1))
    future = torch.full((n, channels + 1, horizon), torch.nan)
    future[:, 1:] = torch.from_numpy(cov[:, :, length:])
    inputs = [
        dict(
            context=p,
            future_covariates=f,
            n_targets=1,
            n_covariates=channels,
            n_future_covariates=channels,
        )
        for p, f in zip(past, future, strict=True)
    ]
    with torch.inference_mode():
        predictions = model.predict(
            inputs, prediction_length=horizon, batch_size=256, cross_learning=False
        )
    median_idx = model.quantiles.index(0.5)
    values = torch.stack([q[0, median_idx, -1] for q in predictions]).numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite Chronos daily visit forecast")
    return values


def run(family, extra):
    sys.path.append(extra)
    sys.path.insert(0, str(PROJECT_ROOT / "code/scripts/external"))
    import torch
    from fm_worker import load_new_model, run_new_model
    from foundation_origins import windows

    torch.set_num_threads(2)
    if family == "chronos":
        from chronos import BaseChronosPipeline

        model = BaseChronosPipeline.from_pretrained(
            "amazon/chronos-2",
            revision="29ec3766d36d6f73f0696f85560a422f50e8498c",
            device_map="cuda",
            torch_dtype=torch.bfloat16,
        )
    else:
        model = load_new_model(family)
    v, _, _, _ = source()
    cal = calendar()
    scale = v.loc[:"2024-01-31"].mean().replace(0, np.nan)
    rel = v / scale
    total = rel.sum(axis=1)
    count = rel.count(axis=1)
    dest = OUT / "visit_models" / family
    dest.mkdir(parents=True, exist_ok=True)
    # Reuse the identical fold dates, fit-eligibility requirement, and 84-day native history.
    for batch in np.array_split(v.columns.to_numpy(), 40):
        path = dest / f"{int(batch[0])}.parquet"
        if path.exists():
            continue
        records = []
        inputs = {m: [] for m in ["base", "peer_lags", "peer_today"]}
        for site in batch:
            y = v[site]
            peers = (total - rel[site].fillna(0)) / (count - rel[site].notna().astype(int))
            x = cal.join(visit_lags(y))
            features = {
                "base": x,
                "peer_lags": x.join(visit_lags(peers).add_prefix("peers_")),
                "peer_today": x.assign(contemporaneous=peers),
            }
            ok = y.notna() & np.isfinite(pd.concat(features.values(), axis=1)).all(axis=1)
            good = []
            for start in pd.date_range("2024-05-01", "2024-12-01", freq="MS"):
                if (ok & (start - pd.Timedelta(days=2) >= DATES)).sum() >= 35:
                    good.extend(
                        np.flatnonzero(
                            ok & (start <= DATES) & (start + pd.offsets.MonthBegin() > DATES)
                        )
                    )
            if not good:
                continue
            pos = np.asarray(good)
            records.append(
                pd.DataFrame(
                    dict(id=site, day=DATES[pos], actual=y.iloc[pos].to_numpy(), target="visits")
                )
            )
            for m, feat in features.items():
                ctx, cov = windows(y.ffill().to_numpy(), feat, pos - 2, 84, 2)
                inputs[m].append((np.nan_to_num(ctx), cov))
        if records:
            frame = pd.concat(records, ignore_index=True)
            for m, samples in inputs.items():
                ctx, cov = map(np.concatenate, zip(*samples, strict=True))
                if family == "chronos":
                    median = chronos_medians(model, ctx, cov)
                else:
                    q, _ = run_new_model(family, ctx, 2, cov, 96, [0.5], model)
                    median = q[:, -1, 0]
                frame["m_" + m] = median.clip(0)
        else:
            frame = pd.DataFrame()
        frame.to_parquet(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        print(family, batch[0], len(frame), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family")
    p.add_argument("--extra", required=True)
    a = p.parse_args()
    run(a.family, a.extra)
