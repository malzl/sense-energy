"""Repeat the main experiment on electricity and keep the forecasts (practice/PROTOCOL.md, study O).

    CUDA_VISIBLE_DEVICES=1 python -Bu keep_main.py [--sources sense uci] [--part 0|1]

`recall/forecast_transfer.py` runs unchanged except for three things: its scoring function is a copy that also records
the deciles it scores, each fit gets a second file with them, and the output folder is a new one. Every repeated fit is
compared with the stored one. Files hold forecasts for single series and stay local.

Per fit (`forecasts/<fit>.npz`): the three scores of keep.scores for every target and scored origin (`s`, `s_later`,
in the units of the paper), the deciles of the earlier targets at 16:30 and midnight as issued (`q`) and at every scored
origin in half precision and score units (`q16`), and those of the later targets at 16:30 and midnight (`q16_later`).
Outcomes and scales are in `<source>-targets.npz`.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/scripts/icml_comparison/recall"))
import forecast_transfer as ft  # noqa: E402
import torch  # noqa: E402
from keep import scores  # noqa: E402

OLD = ft.OUT / "folds"
NEW = Path(os.environ.get("KEEP_MAIN", ROOT / "results/experiments/icml_comparison/keep/main"))
REC = []


@torch.no_grad()
def score(self, rows, norm, arm):
    """Scores.score of forecast_transfer.py, line for line, plus a record of the deciles before they are sorted."""
    n = len(rows)
    assert rows.shape == (n, 399) and len(norm) == n
    cutoffs = ft.assessment(arm)
    aligned = arm in ft.ALIGNED
    out = torch.empty((len(rows), len(cutoffs)), device="cuda", dtype=torch.float64)
    truth = rows[:, 351:].double()
    kept = []
    for k, pos in enumerate(cutoffs):
        width = 351 if aligned else int(pos)
        offset = 0 if aligned else int(351 - pos)
        assert offset + 48 <= 64
        stride = 351 if aligned and pos < 351 else 399
        if (width, stride) not in self.graphs:
            self.prepare(width, stride)
        g, x, y = self.graphs[width, stride]
        part = []
        for j in range(0, len(rows), 256):
            z = x[: min(256, n - j)]
            z.copy_(rows[j : j + 256, :width])
            if aligned:
                z[:, pos:] = torch.nan
            if len(z) == 256:
                g.replay()
                q = y
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    q = self.model(context=z).quantile_preds
            part.append(q[:, :, offset : offset + 48].float().cpu().numpy())
            pred = q[:, :, offset : offset + 48].transpose(-1, -2).double().sort(-1).values
            dev = (pred - truth[j : j + 256, :, None]).abs()
            out[j : j + 256, k] = ((dev - pred * self.center) * self.weights).sum(-1).mean(-1)
        kept.append(np.concatenate(part))
    result = out[:n].cpu().numpy() * 100 / np.asarray(norm, dtype=float)[:, None]
    REC.append(dict(q=kept, y=rows[:, 351:].cpu().numpy(), norm=np.asarray(norm, dtype=float), cutoffs=np.asarray(cutoffs), cr=result))
    return result


def three(r):
    """Scores (targets, origins, 3) in the units of the paper, checked against the CRPS that the fit stored."""
    unit = 100 / r["norm"][:, None]
    s = np.stack([scores(q, r["y"]) * unit for q in r["q"]], 1)
    np.testing.assert_allclose(s[..., 0], r["cr"], rtol=2e-5, atol=2e-6)
    return s.astype("f")


def half(q, norm):
    return (np.stack(q) * (100 / norm)[None, :, None, None]).astype(np.float16)


def one(net, scorer, arm, record, *rest):
    REC.clear()
    scorer = ONE(net, scorer, arm, record, *rest)
    early, late = REC
    main = np.isin(early["cutoffs"], [336, 351])
    assert main.sum() == 2 and np.array_equal(early["cutoffs"], late["cutoffs"])
    src = record.name.split("-")[0]
    targets = NEW / f"{src}-targets.npz"
    if not targets.exists():
        np.savez_compressed(targets, y=early["y"], norm=early["norm"], y_later=late["y"], scale=late["norm"])
    out = dict(cutoffs=early["cutoffs"], s=three(early), s_later=three(late), q=np.stack([q for q, m in zip(early["q"], main, strict=True) if m]),
               q16=half(early["q"], early["norm"]), q16_later=half([q for q, m in zip(late["q"], main, strict=True) if m], late["norm"]))
    old = OLD / record.name
    if old.exists():
        with np.load(old) as f, np.load(record) as g:
            gap = [float(np.abs(f[k] - g[k]).max()) for k in ("cr", "future")]
            same = int(f["at"]) == int(g["at"])
        out["against_first_run"] = np.array([*gap, same])
        print(f"   first run: CRPS within {gap[0]:.1e}, later within {gap[1]:.1e}, same checkpoint {same}", flush=True)
    part = NEW / "forecasts" / (record.stem + ".part")
    with part.open("wb") as f:
        np.savez_compressed(f, **out)
    part.replace(NEW / "forecasts" / record.name)
    REC.clear()
    return scorer


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", choices=ft.SOURCES, default=list(ft.SOURCES))
    ap.add_argument("--part", type=int, choices=[0, 1], help="Complementary halves for two cards.")
    cfg = ap.parse_args()
    (NEW / "forecasts").mkdir(parents=True, exist_ok=True)
    ft.OUT, ONE = NEW, ft.one
    ft.Scores.score, ft.one = score, one
    for f in (NEW / "folds").glob("*.npz"):  # a fit without its forecasts was interrupted: fit it again
        if not (NEW / "forecasts" / f.name).exists():
            f.unlink()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ft.run(cfg)
    torch.cuda.synchronize()
    print("main experiment finished", flush=True)
