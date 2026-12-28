"""Compare a deterministic sample of archived baseline scores with FP32 public APIs on CPU."""

from models import np, tr, OUT, Model, LEVELS, torch
from pathlib import Path
import pandas as pd


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    results = []
    for name in ["t3", "t0"]:
        m = Model(name, device="cpu")
        for src in ["sense", "uci"]:
            path = OUT / f"{name}-{src}-base.npz"
            if not path.exists():
                continue
            base = np.load(path)["cr"]
            x, s, *_ = tr.ft.ordered(src)
            idx = np.random.default_rng(21654).choice(len(base), 128, replace=False)
            raw = x.reshape(-1, 399)[idx].astype("f")
            scale = s.repeat(2)[idx]
            for j, h in enumerate((336, 351)):
                q = []
                for b in np.array_split(raw[:, :h], 8):
                    if name == "t3":
                        forecast = m.api.predict_batch(
                            list(b), horizon=399 - h, return_quantiles=True
                        )
                        batch = np.stack([r.quantiles for r in forecast]).reshape(
                            len(b), 399 - h, 9
                        )
                    else:
                        batch = m.net.predict(
                            torch.from_numpy(b), horizon=399 - h, quantile_levels=LEVELS
                        ).quantiles.numpy()
                    q.append(batch[:, -48:, :])
                a = np.concatenate(q).astype(float)
                w = np.array([0.15] + [0.1] * 7 + [0.15])
                rawerr = (w * abs(a - raw[:, 351:, None])).sum(2)
                spread = (w[:, None] * w[None, :] * abs(a[:, :, :, None] - a[:, :, None, :])).sum(
                    (2, 3)
                )
                reference = (rawerr - 0.5 * spread).mean(1) * 100 / scale
                stored = base[idx, j]
                results.append(
                    [
                        name,
                        src,
                        h,
                        len(stored),
                        reference.mean(),
                        stored.mean(),
                        100 * (stored.mean() / reference.mean() - 1),
                    ]
                )
                print(*results[-1], flush=True)
        del m
    if len(results) == 8:
        out = Path(__file__).resolve().parents[4] / "results/papers/icml_forecast_families/tables"
        out.mkdir(exist_ok=True, parents=True)
        pd.DataFrame(
            results, columns="model source context n reference stored relative_difference".split()
        ).to_csv(out / "precision.csv", index=False)


if __name__ == "__main__":
    run()
