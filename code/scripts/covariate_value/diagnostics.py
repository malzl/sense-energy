"""Summaries at the fit level. Separate repeated seeds from resampled sites and dates."""

import numpy as np
import pandas as pd
from analyse import OUT, bootstrap, gain, get, paired


def randomisation_test(delta, repeats=9999):
    """One-sided paired randomisation test conditional on the unordered phase pairs.

    The sharp null is invariance of the fitted predictor to all swaps of which
    phase draw was assigned to training. This does not test the population value
    of the real input. All model settings and other draws are held fixed.
    """
    rng = np.random.default_rng(12874182)
    diff = np.asarray(delta, dtype=np.float64)
    score = diff.sum()
    exceed = 0
    for start in range(0, repeats, 128):
        size = min(128, repeats - start)
        signs = 2 * rng.integers(0, 2, (size, len(diff)), dtype=np.int8) - 1
        exceed += np.count_nonzero((signs * diff).sum(1) >= score - 1.0e-10)
    return (exceed + 1) / (repeats + 1)


def phases():
    rows = []
    paths = list(OUT.glob("*_c2pair_full_12_11_*.npz"))
    paths += list(OUT.glob("sparse_21_c2_lora_12.npz"))
    paths += list(OUT.glob("sparse_21_c2_zero_12.npz"))
    paths += list(OUT.glob("sparse_*_c3_direct_12_*.npz"))
    paths += list(OUT.glob("*_ttm_direct_1624_1111_16_*.npz"))
    paths += list(OUT.glob("*_ttm_direct_1624_mask_16_*.npz"))
    for path in sorted(paths):
        if "partial" in path.name:
            continue
        items = path.stem.split("_")
        ds, seed, family, recipe, chars = items[:5]
        kind = items[5] if len(items) > 5 else recipe
        d = get(path)
        col = "c" + chars.replace("2", "3")
        if col not in d or "c" + chars not in d:
            continue
        alt = d[col]
        actual = d["c" + chars]
        removed = d["c" + chars.replace("2", "")]
        samples = {s: d["fold"] == f for f, s in enumerate(["training", "excluded", "later"])}
        if kind == "mask":
            m = d["mask"][:, chars.index("2")]
            samples["supplied"] = np.r_[m, np.zeros(len(alt) - len(m), bool)]
            samples["withheld"] = samples["training"] & ~samples["supplied"]
        for sample, sel in samples.items():
            lo, hi = bootstrap(ds, d, sel, alt, actual)
            p = np.nan
            if sample == "training" or sample in ("supplied", "withheld"):
                p = randomisation_test(alt[sel].astype(float) - actual[sel])
            rows.append(
                dict(
                    dataset=ds,
                    seed=seed,
                    model=family,
                    kind=kind,
                    sample=sample,
                    n=sel.sum(),
                    removal_gain=gain(removed[sel], actual[sel]),
                    phase_gain=gain(alt[sel], actual[sel]),
                    lo=lo,
                    hi=hi,
                    phase_p=p,
                    replacement_gain=gain(removed[sel], alt[sel]),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "phase_comparisons.csv", index=False)


def dense():
    path = OUT / "dose_daily.npz"
    if not path.exists():
        return
    d = get(path)
    assert d["all_counts"] @ np.arange(len(d["all_counts"])) == 22000
    freq = d["counts"]
    rows = []
    masks = {"eligible": d["fold"] == 0, "validation": d["fold"] == 1, "later": d["fold"] == 2}
    masks["sampled"] = np.r_[freq > 0, np.zeros(len(d["day"]) - len(freq), bool)]
    for m in range(3):
        masks[["never", "once", "at least twice"][m]] = np.r_[
            np.minimum(freq, 2) == m, np.zeros(len(d["day"]) - len(freq), bool)
        ]
    for label, idx in masks.items():
        for key, exposure in [("c1", "artificial"), ("c2", "real"), ("c13", "new phases")]:
            a, b = d[key], d["c12"]
            lo, hi = bootstrap("sparse", d, idx, a, b)
            rows.append(
                dict(
                    sample=label,
                    n=idx.sum(),
                    exposure=exposure,
                    gain=gain(a[idx], b[idx]),
                    lo=lo,
                    hi=hi,
                    eligible=d["all_counts"].sum(),
                    never_drawn=d["all_counts"][0],
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "daily_sampling.csv", index=False)


def matched_full():
    rows = []
    for path in sorted(OUT.glob("*_c2pair_full_12_11_steps_default_*.npz")):
        if "partial" in path.name:
            continue
        ds, seed = path.stem.split("_")[:2]
        d = get(path)
        train = d["fold"] == 0
        later = d["fold"] == 2
        row = dict(
            dataset=ds,
            seed=seed,
            n_train=train.sum(),
            n_later=later.sum(),
            synthetic_training=gain(d["c1"][train], d["c12"][train]),
            synthetic_later=gain(d["c1"][later], d["c12"][later]),
            real_training=gain(d["c2"][train], d["c12"][train]),
            real_later=gain(d["c2"][later], d["c12"][later]),
        )
        for kind, name, key in [("01", "real", "c2"), ("10", "synthetic", "c1")]:
            ref = path.with_name(path.name.replace("_11_", "_" + kind + "_"))
            if ref.exists():
                r = get(ref)
                paired(d, r)
                np.testing.assert_array_equal(d["counts"], r["counts"])
                row[name + "_refit"] = gain(r[key][later], d["c12"][later])
                lo, hi = bootstrap(ds, d, later, r[key], d["c12"])
                row[name + "_lo"] = lo
                row[name + "_hi"] = hi
        if "real_refit" in row:
            row["exceeds_real_refit"] = row["synthetic_training"] >= row["real_refit"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "full_comparison.csv", index=False)


def repeated():
    """Same outcomes in all three fits. Resample each case with all its scores."""
    rows = []
    for ds in ["sparse", "epf"]:
        files = sorted(
            p
            for p in OUT.glob(f"{ds}_*_c2pair_full_12_11_steps_default_*.npz")
            if "partial" not in p.name
        )
        if len(files) != 3:
            continue
        data = [get(p) for p in files]
        assert [int(d["seed"]) for d in data] == [21, 22, 23]
        first = data[0]
        for d in data[1:]:
            for col in ["site", "day", "group", "fold"]:
                np.testing.assert_array_equal(first[col], d[col])
        contrasts = {
            "synthetic": [d["c1"] for d in data],
            "real": [d["c2"] for d in data],
            "new phases": [d["c13"] for d in data],
        }
        ref = [p.with_name(p.name.replace("_11_", "_01_")) for p in files]
        if all(p.exists() for p in ref):
            contrasts["real refit"] = [get(p)["c2"] for p in ref]
        for contrast, null in contrasts.items():
            a = np.mean(null, axis=0, dtype=np.float64)
            b = np.mean([d["c12"] for d in data], axis=0, dtype=np.float64)
            for i, sample in enumerate(["training", "excluded", "later"]):
                ix = first["fold"] == i
                lo, hi = bootstrap(ds, first, ix, a, b)
                v = [gain(base[ix], d["c12"][ix]) for base, d in zip(null, data, strict=True)]
                rows.append(
                    dict(
                        dataset=ds,
                        comparison=contrast,
                        sample=sample,
                        n=ix.sum(),
                        seeds=len(v),
                        gain=gain(a[ix], b[ix]),
                        lo=lo,
                        hi=hi,
                        minimum=min(v),
                        maximum=max(v),
                    )
                )
    if rows:
        pd.DataFrame(rows).to_csv(OUT / "repeated.csv", index=False)


def k4():
    t = pd.read_csv(OUT / "ranks.csv", dtype={"epoch": str, "channels": str})
    a = t.query("family=='ttm' and channels=='1624'").copy()
    a["exact_order"] = (a.all_order == a.true_order).astype(float)
    a.loc[a["method"] == "no value", "exact_order"] = np.nan
    agg = a.groupby(["dataset", "epoch", "method"]).agg(
        n=("seed", "size"),
        mae=("mae", "mean"),
        spearman=("rho", "mean"),
        top=("correct_best", "sum"),
        order=("exact_order", "sum"),
        regret=("loss", "mean"),
    )
    agg.loc[(slice(None), slice(None), "no value"), ["top", "order"]] = np.nan
    agg.to_csv(OUT / "four_inputs.csv")
    s = pd.read_csv(OUT / "exposure.csv")
    s = s[(s.family == "ttm") & ~s.setting.isin(["z50", "r50"])].copy()
    s["pred_error"] = (s["predict_change"] - s["gap_change"]).abs()
    s["flat_error"] = s.gap_change.abs()
    s["better"] = s.pred_error < s.flat_error
    s.groupby(["dataset", "epoch", "channel"]).agg(
        n=("seed", "size"),
        mae=("pred_error", "mean"),
        no_change_mae=("flat_error", "mean"),
        better=("better", "sum"),
    ).to_csv(OUT / "share_prediction.csv")


def minority():
    rows = []
    for path in sorted(OUT.glob("sparse_21_c3_direct_12_*_16_1e-5_32.npz")):
        kind = path.stem.split("_")[5]
        if kind not in ("r30", "r50", "11"):
            continue
        d = get(path)
        m = d["mask"]
        assert m[:, 1].all()
        for sample, sel in (
            (s, d["fold"] == f) for f, s in enumerate(["training", "excluded", "later"])
        ):
            for label, key in [("temperature", "c2"), ("synthetic", "c1")]:
                a, b = d[key], d["c12"]
                lo, hi = bootstrap("sparse", d, sel, a, b)
                rows.append(
                    dict(
                        kind=kind,
                        share=m[:, 0].mean(),
                        sample=sample,
                        input=label,
                        gain=gain(a[sel], b[sel]),
                        lo=lo,
                        hi=hi,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "chronos3_share.csv", index=False)


def choose():
    """Direct choice between a real and a synthetic input. Positive means real wins."""
    rows = []
    root = "sparse_21_c3_direct_12_"
    for label in ["11", "r30", "r50", "mask", "refit"]:
        files = [
            OUT / f"{root}{tag}_16_1e-5_32.npz"
            for tag in (["01", "10"] if label == "refit" else [label, label])
        ]
        if not all(path.exists() for path in files):
            continue
        d, e = map(get, files)
        paired(d, e)
        for f, sample in enumerate(["training", "excluded", "later"]):
            idx = d["fold"] == f
            a, b = d["c2"], e["c1"]
            lo, hi = bootstrap("sparse", d, idx, a, b)
            lo7, hi7 = bootstrap("sparse", d, idx, a, b, days=7)
            lo28, hi28 = bootstrap("sparse", d, idx, a, b, days=28)
            omit = []
            for group in np.unique(d["group"]):
                sub = idx & (d["group"] != group)
                omit.append(gain(a[sub], b[sub]))
            rows.append(
                dict(
                    kind=label,
                    sample=sample,
                    n=idx.sum(),
                    real=b[idx].mean(),
                    synthetic=a[idx].mean(),
                    gain=gain(a[idx], b[idx]),
                    lo=lo,
                    hi=hi,
                    lo7=lo7,
                    hi7=hi7,
                    lo28=lo28,
                    hi28=hi28,
                    omit_low=min(omit),
                    omit_high=max(omit),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "chronos3_choice.csv", index=False)


def run():
    phases()
    minority()
    choose()
    dense()
    matched_full()
    repeated()
    k4()


if __name__ == "__main__":
    run()
