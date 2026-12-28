"""Generate matched PathFM paths or Chronos-3 quantiles for public data only."""

import os
import sys
import time
from pathlib import Path
from zlib import crc32

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
DATA = ROOT / "results/experiments/icml_scout/public/data"
TEMP = Path(os.environ.get("CALPUBLIC", "/tmp/sense_cal_public_1218"))
LEVELS = np.array(
    [
        0.005,
        0.01,
        0.02,
        0.05,
        0.1,
        0.15,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.45,
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
        0.75,
        0.8,
        0.85,
        0.9,
        0.95,
        0.98,
        0.99,
        0.995,
    ]
)


def tasks():
    files = sorted(DATA.glob("*.npz"))
    assert len(files) == 31
    for f in files:
        with np.load(f) as d:
            ctx = d["ctx"][:, -2048:]
            y = d["y"]
            eligible = np.flatnonzero(
                np.isfinite(y).all(1)
                & np.isfinite(ctx[:, -4:]).all(1)
                & (np.nansum(np.abs(ctx), 1) > 0)
            )
            sel = np.sort(np.random.default_rng(crc32(f.stem.encode())).permutation(eligible)[:64])
            assert len(sel) > 0
            ctx = ctx[sel]
            # Permit missing historical readings. Use past observations only.
            family = f.stem.split("__")[0]
            for prefix in (
                "LOOP_SEATTLE",
                "M_DENSE",
                "SZ_TAXI",
                "ercot",
                "solar",
                "redset",
                "hospital_admissions",
                "uk_covid_utla",
                "us_consumption",
            ):
                if family.startswith(prefix):
                    family = prefix
                    break
            yield f.stem, family, sel, ctx, y[sel], len(eligible)


def run(kind):
    assert kind in ["paths", "margins"]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import torch

    torch.manual_seed(42)
    torch.set_num_threads(2)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.15, 0)
    TEMP.mkdir(exist_ok=True, mode=0o700)
    assert TEMP.stat().st_uid == os.getuid()
    if kind == "paths":
        folder = Path(os.environ.get("PATHFM_ROOT", "/tmp/paths-XcKXbusG"))
        sys.path.insert(0, str(folder / "PathFM/src"))
        from pathfm import PathFMPipeline

        model = PathFMPipeline.from_pretrained(
            str(folder / "model"),
            device="cuda:0",
            num_samples=64,
            seed=42,
            steps=1,
            sampler_method="parallel",
            source_sampling="stratified",
            local_files_only=True,
        )
    else:
        from chronos import Chronos3Pipeline

        folder = (
            Path.home()
            / ".cache/huggingface/hub/models--amazon--chronos-3-base/snapshots/82143e8cca0640097599f53020829e66423e1f20"
        )
        model = Chronos3Pipeline.from_pretrained(
            str(folder), device_map="cuda:0", dtype=torch.bfloat16
        )
        model.model.eval()
        lv = np.array(model.quantiles)
        idx = np.abs(lv[None, :] - LEVELS[:, None]).argmin(-1)
        np.testing.assert_allclose(lv[idx], LEVELS)
    t0 = time.monotonic()
    with torch.inference_mode():
        for i, (name, group, sel, ctx, y, eligible) in enumerate(tasks()):
            dst = TEMP / f"{kind}_{name}.npz"
            if dst.exists():
                with np.load(dst) as d:
                    np.testing.assert_array_equal(d["sel"], sel)
                continue
            h = y.shape[1]
            rows = []
            for j in range(0, len(ctx), 8):
                x = torch.tensor(ctx[j : j + 8], dtype=torch.float32)
                if kind == "paths":
                    model.set_stream(i * 1000 + j)
                    out = (
                        torch.stack(model.predict_samples(x[:, None], prediction_length=h))[:, 0]
                        .float()
                        .cpu()
                        .numpy()
                    )
                else:
                    z = x.to("cuda:0")
                    dz = torch.diff(z, dim=1, prepend=torch.full_like(z[:, :1], float("nan")))
                    resp = model.model(
                        context=torch.cat([z, dz], 0), num_output_patches=(h + 15) // 16
                    )
                    q = resp.quantile_preds[:, idx, :h].transpose(1, 2).float().cpu().numpy()
                    out = np.sort(np.stack(np.split(q, 2), 1), axis=-1)
                assert np.isfinite(out).all(), (name, j)
                rows.append(out)
                time.sleep(0.015)
            with dst.open("xb") as f:
                np.savez(f, sel=sel, forecast=np.concatenate(rows))
            print(
                name,
                len(ctx),
                h,
                round(time.monotonic() - t0, 1),
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )


if __name__ == "__main__":
    run(sys.argv[1])
