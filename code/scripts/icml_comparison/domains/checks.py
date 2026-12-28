"""Confirm daily inputs, benchmark window selection and aggregate arithmetic."""

import numpy as np
import pandas as pd
import torch
from panels import prepare, tr, fit, SOURCES, DAILY, NOTE
from domain_scores import MODELS, folder
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "verify_family", Path(fit.__file__).with_name("validate.py")
)
validate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(validate)
import weekly
import bolt


def inputs():
    ix = torch.arange(262 * 70, dtype=torch.float32).reshape(262, 70)
    # The integer labels identify the exact time and the series.
    for arm in fit.ARMS:
        a, b, c, s = tr.split(262, 0, 0)
        rows = torch.as_tensor(tr.order(a, s))
        valid = rows >= 0
        z = weekly.bank(ix, a, s, arm)
        r = bolt.batches(ix, a, s, arm, 7, 7)
        assert torch.equal(z[:, :, 72], valid.float())
        torch.testing.assert_close(z[:, :, 1:64], r[:, :, 288:351], equal_nan=True)
        for k in (0, 7):
            take = valid & (z[:, :, 71] == k)
            dates = rows[take]
            assert torch.equal(z[take][:, 1 + k : 64], ix[dates, : 63 - k])
            assert torch.isnan(z[take][:, : 1 + k]).all()
            assert torch.equal(z[take][:, 64:71], ix[dates, 63:])
            assert torch.equal(r[take][:, 351 + k : 358 + k], ix[dates, 63:])
            assert torch.isnan(r[take][:, 358 + k :]).all()
            count = torch.bincount(dates, minlength=len(ix))
            assert torch.equal(
                count, torch.as_tensor(a) * (8 if arm == "alternate" else 16 * (k == 7))
            )
    for src in SOURCES:
        (x, _, j, _, d), (z, j2, s2, _, d2) = prepare(src)
        assert x.shape[0] * 2 >= 100 and len(j2) >= 400
        if src in DAILY:
            assert (d % 7 == 0).all() and (d2 % 7 == 0).all()
        if src == "seattle":
            assert np.all((d + 3) % 7 < 5) and np.all((d2 + 3) % 7 < 5)
    print("Both forecast windows, all split boundaries, label counts and input times checked.")


def estimates():
    frame = pd.read_csv(NOTE / "tables/estimates.csv").set_index(
        ["model", "source", "stage", "arm", "metric"]
    )
    counters = pd.read_csv(NOTE / "tables/samples.csv").set_index("source")
    assert len(frame.index.unique()) == len(frame)
    assert np.isfinite(frame.to_numpy()).all() and (frame.lo <= frame.hi).all()
    total = 0
    for src in SOURCES:
        n = int(counters.at[src, "early_targets"])
        l = int(counters.at[src, "later_targets"])
        for name in MODELS:
            validate.FOLDS = folder(name, src)
            total += validate.audit(name, src, n, l, frame)
    print(total, "point estimates independently verified.")
    reference = pd.read_csv(
        fit.OUT.parents[2] / "papers/icml_forecast_families/tables/estimates.csv"
    ).set_index(frame.index.names)
    np.testing.assert_allclose(frame.loc[reference.index], reference, rtol=0, atol=1.0e-9)
    print("Electricity comparisons reproduced.")


if __name__ == "__main__":
    if "all" in __import__("sys").argv:
        estimates()
    else:
        inputs()
