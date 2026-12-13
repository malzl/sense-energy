"""Run the paired half-hour HDD/CDD input ablation on the existing IFS benchmark."""

import argparse

from sense_energy.config import REPORTS_DIR, load_config
from sense_energy.experiments import poc
from sense_energy.experiments.external import run_external
from sense_energy.experiments.zero_shot import run_chronos2


def main(name):
    cfg = load_config("code/configs/experiments/poc.yaml")
    cfg["covariates"]["degree_hours"] = True
    panel = poc.load_panel(cfg)
    origins = poc.make_origins(
        panel, cfg, cfg["test_start"], cfg["test_end"], cfg["origin_stride_days"]
    )
    dest = REPORTS_DIR / "thermal_weather"
    dest.mkdir(exist_ok=True)
    pred = (
        run_chronos2(panel, origins, cfg, "ifs")
        if name == "chronos2"
        else run_external(panel, origins, cfg, name, "ifs")
    )
    pred["model"] = name + "_ifs_degree_hours"
    file = dest / (name + ".parquet")
    pred.to_parquet(file.with_suffix(".partial"), index=False)
    file.with_suffix(".partial").replace(file)
    print(name, len(origins), len(panel.sites), len(pred), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["chronos2", "timestral", "t0gamma"])
    main(parser.parse_args().family)
