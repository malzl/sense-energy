"""Chronos-3 Large with the issued weather is a published forecast: take it from the restored files, not from a new run.
(Base and Chronos-2 were not published with all weather variables.)

    python stored_issued.py           writes RAM/runs/large_rich/issued/<issue>.npz
    python stored_issued.py check     compares them with fresh runs of the same weather (scenario "again")
"""

import sys

import numpy as np
from run_scenarios import KEEP
from scenario_base import RAM, ROOT, panel

sys.path.append(str(ROOT / "code/scripts/hospital_hierarchy"))


def main():
    from forecast_nodes import key_of

    a = panel()
    for model in ("large",):
        folder = RAM / "runs" / f"{model}_rich"
        source = RAM / "hierarchy/sites" / key_of(model, "rich")
        if "check" in sys.argv:
            for f in sorted((folder / "again").glob("*[0-9].npz")):
                with np.load(f) as x, np.load(folder / "issued" / f.name) as y:
                    d = 100 * np.abs(x["q"] - y["q"])
                print(
                    model,
                    f.stem,
                    "largest difference",
                    d.max().round(3),
                    "mean",
                    d.mean().round(4),
                    "% of mean demand",
                )
            continue
        (folder / "issued").mkdir(parents=True, exist_ok=True, mode=0o700)
        n = 0
        for b in a["anchors"]:
            f = folder / "issued" / f"{b}.npz"
            if (source / f"{b}.npz").exists() and not f.exists():
                with np.load(source / f"{b}.npz") as z:
                    p, q = z["p"], z["q"].astype("f4")
                np.savez(f, q=q[:, :, [int(np.abs(p - v).argmin()) for v in KEEP]])
                n += 1
        print(
            model,
            source.name,
            "written",
            n,
            "present",
            len(list((folder / "issued").glob("*[0-9].npz"))),
        )


if __name__ == "__main__":
    main()
