"""Common inputs to the clinical site figures. No external queries."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
D = ROOT / "results/experiments/hospital_forecast_v2"
SRC = ROOT / "code/data"
sys.path.insert(0, str(OUT.parent / "advance_information_ncomms/figures"))
import _fig1 as F  # noqa: E402
import _paper as P  # noqa: E402

sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))

st = P.st


def load_sites():
    y, d, s = P.v2_panel()
    roster = pd.read_csv(D / "roster.csv").sort_values("j")
    assert np.array_equal(roster.j, s.j)
    eric = pd.read_parquet(SRC / "interim/eric_2023_24_site.parquet")
    assert not eric.loc[eric.site_code.isin(roster.site), "site_code"].duplicated().any()
    eric = eric.set_index("site_code").reindex(roster.site)
    s["floor"] = eric.gia_m2.where(eric.gia_m2 > 0).to_numpy()
    s["type"] = np.select([s.acute, s.inpatient], ["acute", "other inpatient"], "other clinical")
    assert (eric.site_type.notna().to_numpy() == s.floor.notna()).all()
    assert (
        s.inpatient.to_numpy()
        == (eric.site_type.notna() & eric.site_type.ne("Non inpatient")).to_numpy()
    ).all()
    return y, d, s


def save(fig, name, data):
    F.pin_width(fig)
    st.save_figure(fig, OUT / "figures" / name, data=data)
