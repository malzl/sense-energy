"""Test a postcode-linked Display Energy Certificate band in the day-ahead tree forecast."""

import argparse
import json

import numpy as np
import pandas as pd
from design import TZ, load
from engineered_scores import SitePanel
from forecast_site_groups import BANDS, site_band_codes
from horizon_baselines import features, fit_quantiles, manifest
from windows import save_predictions

from sense_energy.config import DATA_DIR


def issue_bands(frame):
    sites = pd.Index(frame.site.unique(), name="site")
    postcode = pd.read_parquet(DATA_DIR / "interim/dec_sites.parquet").set_index("site_code")
    postcodes = postcode.postcode_norm.reindex(sites)
    certs = pd.read_parquet(DATA_DIR / "interim/dec_certificates.parquet")
    dates = frame.issue.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    certs = certs.loc[certs.postcode_norm.isin(postcodes) & certs.valid_until.ge(dates.min())]
    if certs.operational_rating.eq(9999).any():
        raise ValueError("Check sentinel ratings before assigning a building band")
    bands = pd.Series(index=frame.index, dtype=object)
    for day, indices in dates.groupby(dates).groups.items():
        # The register gives a date of publication but no time. Use earlier dates only.
        released = certs.loc[certs.registration_date.lt(day)]
        lookup = site_band_codes(released, postcodes, day)
        bands.loc[indices] = frame.loc[indices, "site"].map(lookup)
    assert bands.isin([*BANDS, "Mixed", "No match"]).all()
    return bands


def run(threads):
    out, keys, arrays = load("main")
    dest = out / "dec_inputs"
    dest.mkdir(exist_ok=True)
    frame = manifest("main", keys, arrays, 1, out)
    bands = issue_bands(frame)
    test = frame.loc[frame.split.eq("test")].reset_index(drop=True)
    assert test.scheduled.notna().all()
    test["scheduled"] = test.scheduled.astype(bool)
    test_bands = bands.loc[frame.split.eq("test")].reset_index(drop=True)
    panels = {
        "all": SitePanel(test, arrays),
        "one_band_at_issue": SitePanel(
            test, arrays, selection=test.scheduled & test_bands.isin(BANDS)
        ),
    }
    x, _, scale, y, valid = features(frame, arrays)
    base_dir = out / "horizons/d01"
    base_fit = json.loads((base_dir / "lgb_q_calendar_fit.json").read_text())
    base = np.load(base_dir / "lgb_q_calendar.npy", mmap_mode="r")
    scores, pairs = [], []
    cells = {}

    def score(name, predictions):
        cells[name] = {}
        for sample, panel in panels.items():
            metrics, cells[name][sample] = panel.evaluate(predictions)
            scores.append(dict(sample=sample, model=name, **metrics))
            for other in list(cells)[:-1]:
                for difference in panel.compare(cells[name][sample], cells[other][sample]):
                    pairs.append(dict(sample=sample, model=name, reference=other, **difference))

    score("calendar", base)
    for name in ("linkage", "rating"):
        if name == "linkage":
            x["dec_linked"] = np.repeat(bands.ne("No match").to_numpy(dtype="float32"), 50)
            x["dec_mixed"] = np.repeat(bands.eq("Mixed").to_numpy(dtype="float32"), 50)
        else:
            ordinal = bands.map({band: index for index, band in enumerate(BANDS)})
            x["dec_band"] = np.repeat(ordinal.to_numpy(dtype="float32"), 50)
        grid, fit = fit_quantiles(x, scale, y, valid, frame, threads)
        for key in ("train_rows_eligible", "train_rows_used", "validation_rows"):
            assert fit[key] == base_fit[key]
        save_predictions(dest, name, grid)
        (dest / f"{name}_fit.json").write_text(json.dumps(fit, indent=2, default=float))
        score(name, grid)
        print(f"Scored {name}", flush=True)

    for filename, rows in [("scores", scores), ("paired", pairs)]:
        tmp = dest / f"{filename}.tmp"
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(dest / f"{filename}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    run(parser.parse_args().threads)
