"""Apply the models trained on the original 64 Portuguese meters to all 259 further meters."""

from pathlib import Path
import sys

ROOT = Path(__file__).parent.resolve()
sys.path.append(str(ROOT.parent / "online"))
from extra_portugal import source, panel
from compare import *


def run():
    configure()
    raw = source()
    batches = []
    data = list(panel(raw=raw))
    for k in range(0, len(data), 16):
        ix = data[k : k + 16]
        mm = pd.concat([s[0] for s in ix], ignore_index=True)
        y, h = [np.concatenate([s[l] for s in ix]) for l in (1, 3)]
        f = get_features(mm, y, h)
        target = np.column_stack([y[:, (o + lead) * 2 - 1] for o in ORIGINS for lead in LEADS])
        store = {"issued": stats(f["prior"], target)}
        for src, method, label in (
            ("electricity", "levels", "levels"),
            ("electricity", "residual", "residual"),
            ("electricity", "transport", "transport"),
            ("electricity_distinct", "transport", "simulated"),
        ):
            p = np.mean(trained(f, src, method), 0)
            store[label] = stats(p, target)
        from condition import predict

        for model in ("normal", "copula", "mixture"):
            best = (
                pd.read_csv(ROOT / "fits/electricity_conditioning.csv")
                .query("method==@model")
                .iloc[0]
            )
            store[model] = stats(predict(h, y, best.rho, best.gamma, best.latent), target)
        batches.append((mm, store))
        print(k, len(mm), flush=True)
    meta = pd.concat([s[0] for s in batches], ignore_index=True)
    store = {
        name: {metric: np.concatenate([s[1][name][metric] for s in batches]) for metric in d}
        for name, d in store.items()
    }
    assert len(meta) == 259 * 363 and meta.j.nunique() == 259
    tab = summarize(
        "other_portugal",
        meta,
        store,
        "scores/other_portugal.csv",
        ["issued", "levels", "residual", "transport", "simulated", "mixture"],
    )
    print(
        tab.query('ref=="transport" and metric=="crps"')[
            ["method", "mean", "diff", "low", "high", "negative"]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
