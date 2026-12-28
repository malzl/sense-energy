"""Compute forecasts on the remaining public case indices without storing paths on disk."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from public_inputs import DATA, LEVELS, tasks

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
import torch


def remaining():
    for name, family, used, _, _, n in tasks():
        with np.load(DATA / (name + ".npz")) as d:
            ctx = d["ctx"][:, -2048:]
            y = d["y"]
            eligible = np.flatnonzero(
                np.isfinite(y).all(1)
                & np.isfinite(ctx[:, -4:]).all(1)
                & (np.nansum(np.abs(ctx), 1) > 0)
            )
            sel = np.setdiff1d(eligible, used)
            assert len(sel) + len(used) == n and not np.intersect1d(sel, used).size
            yield name, family, sel, ctx[sel], y[sel]


def setup():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.13, 0)


@torch.inference_mode()
def chronos():
    from chronos import Chronos3Pipeline

    setup()
    repo = (
        Path.home()
        / ".cache/huggingface/hub/models--amazon--chronos-3-base/snapshots/82143e8cca0640097599f53020829e66423e1f20"
    )
    net = Chronos3Pipeline.from_pretrained(str(repo), device_map="cuda:0", dtype=torch.bfloat16)
    net.model.eval()
    lv = np.array(net.quantiles)
    idx = np.abs(lv[None, :] - LEVELS[:, None]).argmin(-1)
    np.testing.assert_allclose(lv[idx], LEVELS)
    for name, _, sel, ctx, y in remaining():
        h = y.shape[1]
        rows = []
        for j in range(0, len(y), 32):
            z = torch.tensor(ctx[j : j + 32], dtype=torch.float32, device="cuda:0")
            resp = net.model(context=z, num_output_patches=(h + 15) // 16)
            q = resp.quantile_preds[:, idx, :h].transpose(1, 2).float().cpu().numpy()
            rows.append(np.sort(q, axis=-1))
        q = np.concatenate(rows)
        assert np.isfinite(q).all()
        f = sys.stdout.buffer
        f.write((name + "\n").encode())
        f.write(sel.astype("<i8").tobytes())
        f.write(q.astype("<f4").tobytes())
        f.flush()


def assess(task):
    from bands import forecasts
    from operations import exact, limits, pairwise, quantiles, relax, results

    name, family, x, q, y = task
    extra = "--envelopes" in sys.argv
    vv = forecasts(x, q, LEVELS, extended=extra)
    col = exact(x, quantiles(q, 32, LEVELS))
    pairs = pairwise(x, col, lam=4, sweeps=2)
    vv.update(column=col, pairs=pairs, relax=relax(x, pairs, *limits(q, LEVELS, 32)))
    cap = forecasts(x, q[:, :, 3:-3], LEVELS[3:-3], extended=extra)
    vv.update({"cap_" + k: v for k, v in cap.items() if k != "native"})
    return results(name, family, vv, y)


@torch.inference_mode()
def main():
    from operations import evaluate

    setup()
    root = Path(os.environ.get("PATHFM_ROOT", "/tmp/paths-XcKXbusG"))
    sys.path.insert(0, str(root / "PathFM/src"))
    from pathfm import PathFMPipeline

    net = PathFMPipeline.from_pretrained(
        str(root / "model"),
        device="cuda:0",
        num_samples=32,
        seed=42,
        steps=1,
        sampler_method="parallel",
        source_sampling="stratified",
        local_files_only=True,
    )
    env = Path.home() / "fm-envs/chronos3/bin/python"
    with (
        subprocess.Popen([str(env), "-B", __file__, "margins"], stdout=subprocess.PIPE) as pipe,
        ThreadPoolExecutor(max_workers=6) as pool,
    ):
        outs = []
        for i, (name, family, sel, ctx, y) in enumerate(remaining()):
            h = y.shape[1]
            chunks = []
            for j in range(0, len(ctx), 12):
                z = torch.tensor(ctx[j : j + 12, None], dtype=torch.float32)
                net.set_stream(600000 + i * 10000 + j)
                chunks.append(
                    torch.stack(net.predict_samples(z, prediction_length=h))[:, 0]
                    .float()
                    .cpu()
                    .numpy()
                )
            x = np.concatenate(chunks)
            assert np.isfinite(x).all()
            stream = pipe.stdout
            check = stream.readline().decode().strip()
            assert check == name, (check, name)
            np.testing.assert_array_equal(np.frombuffer(stream.read(len(y) * 8), dtype="<i8"), sel)
            q = np.frombuffer(stream.read(len(y) * h * len(LEVELS) * 4), dtype="<f4").reshape(
                len(y), h, len(LEVELS)
            )
            scale = np.nanmean(np.abs(ctx.astype(float)), axis=1)
            assert np.min(scale) > 0
            jobs = []
            for j in range(0, len(y), 96):
                s = slice(j, j + 96)
                jobs.append(
                    pool.submit(
                        assess,
                        (
                            name,
                            family,
                            x[s] / scale[s, None, None],
                            q[s] / scale[s, None, None],
                            y[s] / scale[s, None],
                        ),
                    )
                )
            outs.append(jobs)
            print(name, len(y), flush=True)
            if i >= 2:
                outs[-3][-1].result()
        assert pipe.wait() == 0
    units = []
    for group in outs:
        data = [j.result() for j in group]
        row = data[0].copy()
        row["n"] = sum(d["n"] for d in data)
        for k in ("metrics", "diag"):
            row[k] = {
                m: {a: np.concatenate([d[k][m][a] for d in data]) for a in v}
                for m, v in row[k].items()
            }
        units.append(row)
    assert sum(r["n"] for r in units) == 36118
    suffix = "_envelopes" if "--envelopes" in sys.argv else ""
    evaluate.report(
        units,
        [
            "native",
            "rank",
            "ecc",
            "smooth",
            "column",
            "pairs",
            "interval",
            "relax",
            "cap_ecc",
            "cap_rank",
            "cap_interval",
            "band",
        ],
        "expanded" + suffix,
    )


if __name__ == "__main__":
    if "margins" in sys.argv:
        chronos()
    else:
        main()
