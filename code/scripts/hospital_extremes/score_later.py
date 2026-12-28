"""CRPS of the Chronos runs with the issued and with the realised weather. The Chronos environment has no scorer, so these runs
kept all quantiles ("full"); this script scores them with the scorer of the comparison.

    python score_later.py          writes RAM/scores/<model>_rich_<scenario>.npz (issue numbers, crps [issue, site, half-hour])
"""

import numpy as np
from run_scenarios import HOURS
from scenario_base import RAM, panel

SCORES = RAM / "scores"
FEWEST = 40  # issues: a run that the time limit cut off is not scored


def main():
    from cadence_scores import score_fresh
    from grid import P

    a = panel()
    SCORES.mkdir(exist_ok=True, mode=0o700)
    for model in ("base", "chronos2", "large"):
        folder = RAM / "runs" / f"{model}_rich"
        files = {
            n: {int(f.stem): f for f in (folder / n).glob("*[0-9].npz")}
            for n in ("issued", "realised")
        }
        both = sorted(files["issued"].keys() & files["realised"].keys())
        if len(both) < FEWEST:
            print(model, "not scored: only", len(both), "issues")
            continue
        for name, have in files.items():
            c = np.full((len(both), 77, HOURS), np.nan, "f4")
            for i, b in enumerate(both):
                with np.load(have[b]) as z:
                    full = z["full"].astype("f4") if "full" in z.files else None
                if (
                    full is None
                ):  # Large with the issued weather is a stored forecast (stored_issued.py)
                    with np.load(RAM / "hierarchy/sites/rich" / f"{b}.npz") as z:
                        np.testing.assert_allclose(z["p"], P, atol=1e-6)
                        full = z["q"].astype("f4")
                q = full
                levels = {103: P, 21: np.r_[0.01, np.arange(5, 100, 5) / 100, 0.99]}[q.shape[-1]]
                q = np.concatenate([q, q[:, -1:].repeat(384 - HOURS, axis=1)], axis=1)
                c[i] = score_fresh(a, b, q, levels)["crps"][:, :HOURS]
            np.savez(SCORES / f"{model}_rich_{name}.npz", issues=both, crps=c)
            print(
                model,
                name,
                len(both),
                "issues, CRPS",
                round(100 * float(np.nanmean(c)), 3),
                "% of mean demand",
                flush=True,
            )


if __name__ == "__main__":
    main()
