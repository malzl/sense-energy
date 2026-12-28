"""Complete the two existing weather-free TimeXer forecasts at all four issue times."""

import os, sys, time, shutil
import torch
import numpy as np
from ensemble_source import ROOT
from ifs4_native import WX4, OUTPUT, RUN_OFFSETS
from ensemble_score import store
from grid import P

sys.path.insert(0, str(ROOT / "code/scripts/hospital_transformer"))
from data import Panel
from evaluate import networks, forecast
from testscore import SCORES


def main(end):
    assert os.getenv("SENSE_TIMEXER_LANE") == "1" and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    panel = Panel()
    panel.wx.clear()
    panel.past.clear()
    a = panel.a
    for key in ["calendar", "history"]:
        nets, lookback = networks(key, panel)
        tag = "timexer_" + key
        with np.load(SCORES / (tag + ".npz")) as archive:
            np.testing.assert_array_equal(archive["anchors"], a["anchors"])
            daily = archive["crps"]
        for off in RUN_OFFSETS:
            for i, b in enumerate(a["anchors"]):
                if time.time() > end - 10:
                    return
                path = OUTPUT / "mean" / tag / str(off) / str(b)
                if (path / "scores.npz").exists():
                    continue
                if shutil.disk_usage(WX4).free < 36 * 2**30:
                    raise OSError("disk reserve")
                q = forecast(nets, int(b + off), panel=panel, inputs=key, lookback=lookback)
                assert np.isfinite(q).all() and q.shape == (77, 336, len(P))
                path.mkdir(exist_ok=True, parents=True)
                store(path, tag, a, int(b), off, (q * a["scale"][:, None, None]).astype("f"), P)
                if off == 0:
                    with np.load(path / "scores.npz") as z:
                        np.testing.assert_allclose(
                            z["crps"], daily[i], atol=2e-5, rtol=1e-5, equal_nan=True
                        )


if __name__ == "__main__":
    os.umask(0o077)
    main(int(sys.argv[1]))
