"""One controlled covariate intervention for a previously constant binary holiday indicator."""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from design import DATES, load
from engineered_scores import SitePanel
from horizon_covariates import forecast
from horizon_design import LEADS, at_lead, path_for
from horizon_foundation import initialize
from windows import CAL, LENGTH


def exposed(keys, a):
    last = keys["last"].to_numpy()
    end = (keys["first"] + keys.n).to_numpy()
    indicator = a["calendar"][:, CAL.index("holiday")]
    cumulative = np.r_[0, np.cumsum(indicator, dtype="int64")]
    past = cumulative[last + 1] - cumulative[last + 1 - LENGTH]
    future = cumulative[end] - cumulative[last + 1]
    return ((past == 0) & (future > 0)) | ((past == LENGTH) & (future < end - last - 1))


def run(study, pipe):
    out, k, a = load(study)
    test = k[k.split.eq("test")].reset_index(drop=True)
    records, paired, support = [], [], []
    scheduled = SitePanel(test, a)
    norm = pipe.model.instance_norm
    for lead in LEADS:
        keys = at_lead(test, a, lead)
        hit = exposed(keys, a)
        count = 0

        def unit_scale(module, args):
            nonlocal count
            if len(args) != 2:
                return None
            x, (loc, scale) = args
            finite = torch.isfinite(x)
            binary = ((~finite) | (x == 0) | (x == 1)).all(dim=-1, keepdim=True)
            changes = (finite & (x != loc)).any(dim=-1, keepdim=True)
            use = binary & changes & (scale == module.eps) & ((loc == 0) | (loc == 1))
            count += int(use.sum().item())
            return x, (loc, torch.where(use, torch.ones_like(scale), scale))

        horizon = int((keys["first"] + keys.n - 1 - keys["last"]).max())
        archived = np.load(path_for(out, "chronos2_calendar", lead))
        native, altered = archived.copy(), archived.copy()
        for start in range(0, len(keys), 256):
            sl = slice(start, start + 256)
            if not hit[sl].any() and start != 0:
                continue
            batch = keys.iloc[sl]
            native[sl] = np.maximum(forecast(pipe, batch, a, horizon), 0)
            hook = norm.register_forward_pre_hook(unit_scale)
            try:
                altered[sl] = np.maximum(forecast(pipe, batch, a, horizon), 0)
            finally:
                hook.remove()
        if count != hit.sum():
            raise ValueError(
                f"{study} D{lead}: altered {count} calendar rows; expected {hit.sum()}"
            )
        if not np.array_equal(native[~hit], altered[~hit]):
            raise ValueError("Non-exposed site forecasts changed")
        support.append(
            dict(
                lead=lead,
                matched_scheduled_readings=len(scheduled.y),
                exposed_scheduled_readings=int((scheduled.mask & hit[:, None]).sum()),
                exposed_all_site_days=int(hit.sum()),
                all_test_site_days=len(test),
                native_vs_archive_max_kwh=np.abs(native - archived).max(),
            )
        )
        for group, select in [
            ("scheduled", None),
            ("exposed scheduled", test.scheduled.to_numpy() & hit),
            ("bank holidays", test.holiday),
            ("exposed bank holidays", test.holiday.to_numpy() & hit),
        ]:
            if select is not None and not np.any(select):
                continue
            p = scheduled if select is None else SitePanel(test, a, selection=select)
            b = {}
            for arm, grid in [("native", native), ("unit_binary_scale", altered)]:
                result, b[arm] = p.evaluate(grid)
                records.append(dict(lead=lead, model=arm, group=group, **result))
            paired.extend(
                dict(lead=lead, group=group, **v)
                for v in p.compare(b["unit_binary_scale"], b["native"])
            )
        print(study, lead, count, "calendar rows changed", flush=True)
    dest = out / "chronos_internal"
    dest.mkdir(exist_ok=True)
    for name, rows in [
        ("holiday_scores", records),
        ("holiday_paired", paired),
        ("holiday_support", support),
    ]:
        pd.DataFrame(rows).to_csv(dest / (name + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", choices=list(DATES), nargs="+", default=list(DATES))
    args = p.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model = initialize("chronos2")
    for study in args.studies:
        run(study, model)
