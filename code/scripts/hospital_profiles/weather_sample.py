"""One optional regional request to verify that lead-day 3–7 fields can be retrieved."""

import json
import sys
import tempfile
from pathlib import Path

import eccodes
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/src"))
from sense_energy.data.tigge import build_request, make_client  # noqa: E402


def sample():
    dest = ROOT / "results/experiments/clinical_review/profiles/weather_sample.json"
    cfg = yaml.safe_load((ROOT / "code/configs/tigge.yaml").read_text())
    cfg.update(times=["00:00"], leadtime_hours=list(range(72, 193, 6)))
    cfg["variables"].remove("snow_fall_water_equivalent")
    request = build_request("control_forecast", 2025, 6, cfg)
    request["day"] = ["24"]
    rows = set()
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "sample.grib"
        try:
            make_client().retrieve("tigge-forecasts", request, str(path))
        except Exception as error:
            response = getattr(error, "response", None)
            print(
                "ECMWF retrieval failed",
                type(error).__name__,
                getattr(response, "status_code", None),
            )
            raise SystemExit(1) from None
        with path.open("rb") as f:
            while (g := eccodes.codes_grib_new_from_file(f)) is not None:
                try:
                    assert eccodes.codes_get(g, "dataDate") == 20250624
                    assert eccodes.codes_get(g, "dataTime") == 0
                    rows.add((eccodes.codes_get(g, "shortName"), eccodes.codes_get(g, "endStep")))
                finally:
                    eccodes.codes_release(g)
        fields = sorted({x for x, _ in rows})
        assert len(fields) == 7 and rows == {(k, h) for k in fields for h in cfg["leadtime_hours"]}
        result = {
            "cycle": "2025-06-24T00:00Z",
            "fields": fields,
            "steps": cfg["leadtime_hours"],
            "messages": len(rows),
            "bytes": path.stat().st_size,
        }
        dest.write_text(json.dumps(result, indent=2) + "\n")
        print(result)


if __name__ == "__main__":
    sample()
