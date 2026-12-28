"""Member-conditioned forecasts with the three fixed TimeXer checkpoints."""

import time, os, sys, shutil
import numpy as np
import torch
from ensemble_source import WX, ROOT
from ensemble_paths import directory, paths, OFFSET, meta
from ensemble_score import pool, store
from grid import P

sys.path.insert(0, str(ROOT / "code/scripts/hospital_transformer"))
from data import Panel, HOURS
from evaluate import networks, forecast


@torch.inference_mode()
def issue(panel, nets, lookback, key, b, name, mode, check=False):
    a = panel.a
    x = torch.full((77,), b, device=panel.device)
    j = torch.arange(77, device=panel.device)
    hist = panel.window(x, j, lookback)
    base = panel.external(x, j, lookback, key)
    run = int(a["runs"][b])
    age = int(a["slotutc"][b] - 48 * run)

    def predict(history, extern):
        with torch.autocast(panel.device, dtype=torch.bfloat16):
            parts = [n(history, extern).sort(-1).values.clamp(min=0) for n in nets]
        return torch.stack(parts).mean(0).float()

    if check:
        original = forecast(nets, b, panel=panel, inputs=key, lookback=lookback)
        np.testing.assert_allclose(
            predict(hist, base).cpu().numpy(), original, rtol=1e-6, atol=1e-6
        )
        print("TimeXer benchmark check passed", key, flush=True)
    t = (paths(name, mode, "temp", run, age, False, HOURS) - 10) / 6
    fields = [t]
    if key == "solar":
        fields.append(paths(name, mode, "sun_mean", run, age, False, HOURS) / 200)
    f = torch.as_tensor(np.stack(fields, 2), device=panel.device)
    assert f.shape[:2] == (77, 51) and f.shape[-1] == HOURS
    out = []
    for start in range(0, 77, 5):
        h = hist[start : start + 5].repeat_interleave(51, dim=0)
        e = base[start : start + 5].repeat_interleave(51, dim=0)
        e[:, 7:, -HOURS:] = f[start : start + 5].flatten(0, 1)
        out.append(predict(h, e).cpu().numpy())
    z = np.concatenate(out).reshape(77, 51, HOURS, len(P))
    assert np.isfinite(z).all()
    return z


def run(smoke):
    import concurrent.futures

    torch.set_num_threads(1)
    if os.getenv("SENSE_TIMEXER_LANE") != "1" or torch.cuda.device_count() != 1:
        raise RuntimeError("use guarded lane")
    panel = Panel()
    a = panel.a
    first = meta("aifs")["days"][0]
    with np.load(WX / "aifs/temp_fit.npz") as z:
        warm = first + int(z["warm"])
    checked = set()
    for off in OFFSET:
        for key in ["temperature", "solar"]:
            nets, lookback = networks(key, panel)
            anchors = a["anchors"]
            runs = a["runs"][anchors + off]
            for mask in [runs >= warm, (runs >= first) & (runs < warm), runs < first]:
                for b in anchors[mask]:
                    b = int(b)
                    for name in ["ifs", "aifs"]:
                        if name == "aifs" and a["runs"][b + off] < first:
                            continue
                        for mode in ["ecc", "raw"]:
                            if name == "aifs" and mode == "ecc" and a["runs"][b + off] < warm:
                                continue
                            folder = directory("timexer_" + key, name, mode, off, b)
                            if (folder / "scores.npz").exists():
                                continue
                            if shutil.disk_usage(WX).free < 50 * 2**30:
                                raise OSError("Disk reserve")
                            tic = time.monotonic()
                            z = issue(
                                panel, nets, lookback, key, b + off, name, mode, key not in checked
                            )
                            checked.add(key)
                            print(
                                key,
                                off,
                                b,
                                name,
                                mode,
                                "gpu seconds",
                                round(time.monotonic() - tic, 2),
                                flush=True,
                            )
                            # Each member gets the same averaging over seeds as the original.
                            with concurrent.futures.ThreadPoolExecutor(5) as executor:
                                q = np.stack(list(executor.map(lambda r: pool(r, P), z)))
                            q = (q * a["scale"][:, None, None]).astype("f")
                            folder.mkdir(exist_ok=True, parents=True)
                            store(folder, "timexer_" + key, a, b, off, q, P)
                            if smoke:
                                return


if __name__ == "__main__":
    os.umask(0o077)
    run("--smoke" in sys.argv)
