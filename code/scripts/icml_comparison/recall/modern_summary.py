"""Fixed calendar comparison of scores from matched fits, including pre-training scores."""

from pathlib import Path
import numpy as np
import pandas as pd
from analyse import DEST, scores
from application import weights
from bridge import predict, relative, same, read
from diagnosis import matrix

SOURCES = ("sense", "uci")
EPOCHS = (0, 1, 2, 4, 8, 16)


def estimate(anchor, ref, reused, held, share, epoch, src, model, rate):
    def stats(x):
        a, b, c, d, e, m = x.T
        return dict(
            early=e,
            midnight=m,
            early_gain=relative(a, e),
            midnight_gain=relative(b, m),
            before=relative(a, b),
            reused=relative(c, d),
            withheld=relative(e, m),
            distortion=relative(e, m) - relative(c, d),
            avg_gain=relative(a + b, e + m),
        )

    terms = np.column_stack([a.reshape(-1, 2) for a in (ref, reused, held)])
    stats0 = {k: v.item() for k, v in stats(terms.mean(0, keepdims=True)).items()}
    zero = terms[:, :2].mean(0)
    row = dict(
        data=src,
        model=model,
        rate=rate,
        share=share,
        epoch=epoch,
        initialA=zero[0],
        initialB=zero[1],
        **stats0,
    )
    groups = anchor["group"].repeat(2)
    day = anchor["day"].ravel()
    ww = weights(groups, day, np.column_stack([terms, np.ones(len(terms))]))
    for key, v in stats(ww[:, :6] / ww[:, 6:]).items():
        row[key + "_lo"], row[key + "_hi"] = np.percentile(v, [2.5, 97.5])
    return row


def scores_for(src, model, rate, share):
    prefix = f"future_{src}_tiny_718_issue_random_future"
    modern = model == "chronos2"
    original = read(prefix)
    anchor = read(f"modern_{src}_718_50_{rate}") if modern else read(f"grid_{src}_tiny_718_50")
    same(original, anchor, ("day", "group", "site", "bit", "train"))
    assert anchor["train"].all() and anchor["tagged"].all()
    initial = anchor["cr_0"] if modern else original["cr_0"]
    folds = []
    for seed in range(840, 845):
        grid = read(f"grid_{src}_tiny_{seed}_{share}")
        d = read(f"modern_{src}_{seed}_{share}_{rate}") if modern else grid
        same(original, d)
        same(grid, d, ("day", "group", "site", "bit", "train", "tagged"))
        if modern:
            np.testing.assert_allclose(d["cr_0"], initial, atol=1.0e-6)
        folds.append(d)
    mask = np.stack([d["train"] for d in folds])
    assert (mask.sum(0) == 4).all()
    rows = []
    for e in EPOCHS:
        cr = anchor[f"cr_{e}"] if e else initial
        m = matrix(cr, anchor["bit"]).mean(0)
        q = predict(m, share)
        p = scores(cr, anchor["bit"])
        arr = np.stack([d[f"cr_{e}"] for d in folds]) if e else np.stack([initial] * 5)
        assert np.isfinite(arr).all() and np.isfinite(cr).all()
        r = (arr * mask[:, :, None, None]).sum(0) / 4
        w = (arr * (~mask[:, :, None, None])).sum(0)
        row = estimate(anchor, initial, r, w, share, e, src, model, rate)
        row.update(
            n=p["n"],
            recovered=p["rate"],
            count=p["k"],
            g=p["value"],
            area=p["cert"],
            cutoff=p["c"],
            maximum=p["h"],
            p=p["p"],
            advantage=p["advantage"],
            projected=q["predicted"],
            predicted_distortion=q["shift"],
        )
        rows.append(row)
    return rows


def main():
    report = []
    for source in SOURCES:
        for s in (50, 70, 90):
            report += scores_for(source, "bolt", 4, s)
        for rate in (6, 5):
            report += scores_for(source, "chronos2", rate, 70)
    table = pd.DataFrame(report)
    y = pd.read_csv(DEST / "mix.csv")
    k = ["data", "share", "epoch"]
    j = table.query("model=='bolt' and epoch>0").merge(
        y, on=k, suffixes=["", "_grid"], validate="one_to_one"
    )
    assert len(j) == len(SOURCES) * 15
    for v in ("reused", "withheld", "distortion", "g"):
        np.testing.assert_allclose(j[v], j[v + "_grid"], atol=1.0e-8)
    np.testing.assert_allclose(j.distortion_lo, j.distortion14_lo, atol=1.0e-8)
    table.to_csv(DEST / "modern.csv", index=False)
    print(
        table.query("epoch in (4,16)")[
            [
                "data",
                "model",
                "share",
                "rate",
                "epoch",
                "recovered",
                "area",
                "early_gain",
                "midnight_gain",
                "reused",
                "withheld",
                "distortion",
                "distortion_lo",
                "distortion_hi",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
