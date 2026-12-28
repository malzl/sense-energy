"""Reproduce the corpus and model-size contrasts published in GIFT-Eval.

Read GIFT-Eval v2 Tables 20--23 plus pinned public leaderboard results.
Raw source files can be supplied offline. No forecast model or dataset download.
"""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from pypdf import PdfReader

REV = "d0984c1a006683152555eda484c7262266eaf92a"
PDF = "https://arxiv.org/pdf/2410.10393v2"
SPACE = "https://huggingface.co/spaces/Salesforce/GIFT-Eval/resolve/" + REV + "/results/"
SIZES = dict(S="Moirai_small", B="Moirai_base", L="Moirai_large")
HORIZONS = ["short", "medium", "long"]
SCORE = "eval_metrics/mean_weighted_sum_quantile_loss"
M = ["Moirai2", "MoiraiAgent", "MoiraiAgent-leaking", *SIZES.values()]
DEFAULT = Path("results/experiments/icml_comparison/followup/gift")


def fetch(url, dest):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=30) as f:
            data = f.read(12_000_001)
        if len(data) > 12_000_000:
            raise ValueError(f"Oversize response for {url}")
        dest.write_bytes(data)
    return dest


def parse_paper(pdf, metric="CRPS"):
    doc = PdfReader(pdf)
    assert len(doc.pages) == 28
    benchmark, comparisons = [], []
    for page in doc.pages[23:26]:
        for row in page.extract_text().splitlines():
            if ", " not in row or f" {metric} " not in row:
                continue
            key, vals = row.replace("−", "-").split(f" {metric} ")
            ds, horizon, freq = key.split(", ")
            if horizon not in HORIZONS:
                continue
            scores = vals.split()
            assert len(scores) == 22 and float(scores[1]) == 1, (key, scores)
            benchmark.append(
                dict(
                    task=f"{ds}/{freq}/{horizon}",
                    dataset=ds,
                    freq=freq,
                    horizon=horizon,
                    **dict(
                        zip(
                            ["benchmark_" + k for k in SIZES],
                            map(float, scores[18:21]),
                            strict=True,
                        )
                    ),
                )
            )
    for row in doc.pages[26].extract_text().splitlines():
        if " Moi" not in row or "Leakage" in row:
            continue
        row = row.replace("hierarchical_sale,", "hierarchical_sales,")
        match = re.fullmatch(r"([a-z_]+)(?:, ([0-9A-Z]+))? Moi( Leak)?\.\s*([SBL])\s*(.*)", row)
        assert match, row
        ds, freq, orig, size, vals = match.groups()
        # The restaurant row is daily, and hierarchical_sale is a typo in one line.
        assert freq or ds == "restaurant"
        values = vals.split()[int(metric == "CRPS") :: 2]
        for hz, val in zip(HORIZONS, values, strict=True):
            if val != "NA":
                comparisons.append(
                    (
                        f"{ds}/{freq or 'D'}/{hz}",
                        ("orig_" if orig else "retrained_") + size,
                        float(val),
                    )
                )
    bench = pd.DataFrame(benchmark).set_index("task", verify_integrity=True)
    t23 = pd.DataFrame(comparisons, columns=["task", "model", "value"]).pivot(
        index="task", columns="model", values="value"
    )
    assert len(bench) == 97 and t23.shape == (17, 6) and t23.notna().all().all()
    assert set(t23.index) <= set(bench.index)
    return bench, t23


def leaderboard(root):
    data = {}
    manifest = {}
    for model in M:
        paths = {f: root / model / f for f in ("all_results.csv", "config.json")}
        cfg = json.loads(paths["config.json"].read_text())
        data[model] = pd.read_csv(paths["all_results.csv"]).set_index(
            "dataset", verify_integrity=True
        )[SCORE]
        manifest[model] = {k: cfg[k] for k in ["testdata_leakage", "model_link", "model_type"]}
        for f, path in paths.items():
            manifest[model][f + "_sha256"] = sha256(path.read_bytes()).hexdigest()
    z = pd.DataFrame(data)
    assert z.shape == (97, len(M)) and (z > 0).all().all()
    return z, manifest


def reduction(x):
    """x is log score ratio, lower better. Report percent reduction."""
    return 100 * (1 - np.exp(x))


def paper_checks(p):
    for k in SIZES:
        p[f"diff_{k}"] = abs(p["benchmark_" + k] - p["retrained_" + k])
        p[f"log_ratio_{k}"] = np.log(p["orig_" + k] / p["retrained_" + k])
    p["inconsistent"] = p[["diff_" + k for k in SIZES]].max(axis=1) > 0.006
    # Compare Large vs Small in each corpus. Differences are percentage points
    # of the published relative metric, with the Small score as denominator.
    for source in ["orig", "retrained", "benchmark"]:
        p[f"{source}_advantage"] = 100 * (1 - p[f"{source}_L"] / p[f"{source}_S"])
    p["change_pp"] = p.orig_advantage - p.retrained_advantage
    p["reversal"] = p.orig_advantage * p.retrained_advantage < 0
    p["clear_reversal"] = (
        p.reversal
        & ((p.orig_L - p.orig_S).abs() > 0.0100001)
        & ((p.retrained_L - p.retrained_S).abs() > 0.0100001)
    )
    p["log_interaction"] = p["log_ratio_L"] - p["log_ratio_S"]
    assert np.isclose(p.loc["loop_seattle/5T/medium", "orig_L"], 0.31)
    assert np.isclose(p.loc["loop_seattle/5T/long", "retrained_S"], 0.57)
    for h1, h2 in [("medium", "short"), ("long", "medium")]:
        six = [x + "_" + y for x in ["orig", "retrained"] for y in SIZES]
        assert p.loc[f"loop_seattle/H/{h1}", six].equals(p.loc[f"m_dense/H/{h2}", six])
    return p


def summary(p, label):
    df = dict(
        sample=label,
        tasks=len(p),
        datasets=p.dataset.nunique(),
        reversals=p.reversal.sum(),
        clear_reversals=p.clear_reversal.sum(),
    )
    cols = ["log_ratio_S", "log_ratio_B", "log_ratio_L", "log_interaction"]
    for scheme, vals in [("task", p[cols]), ("dataset", p.groupby("dataset")[cols].mean())]:
        df.update({scheme + "_" + k + "_reduction_pct": reduction(vals[k].mean()) for k in cols})
    return df


def compare_public(bench, space, inconsistent):
    d = bench[["dataset", "freq", "horizon", "overlap_group"]].copy()
    d["dataset"] = d.dataset.str.replace(r"^m4_.*", "m4", regex=True)
    assert d.dataset.nunique() == 23
    d["paper_LS"] = np.log(bench.benchmark_L / bench.benchmark_S)
    d["public_LS"] = np.log(space.Moirai_large / space.Moirai_small)
    d["difference"] = d.public_LS - d.paper_LS
    d["public_successive_small"] = np.log(space.Moirai2 / space.Moirai_small)
    d["public_agent"] = np.log(space["MoiraiAgent-leaking"] / space.MoiraiAgent)
    cols = list(d.columns[4:])
    rows = []
    for label, z in [
        ("all", d),
        ("consistent", d.drop(index=inconsistent)),
        (
            "include_unlisted_sibling",
            d.assign(overlap_group=d.overlap_group.replace("same_source_unlisted", "table23")),
        ),
        ("omit_Seattle", d.loc[d.dataset != "loop_seattle"]),
        ("omit_Seattle_m_dense", d.loc[~d.dataset.isin(["loop_seattle", "m_dense"])]),
    ]:
        for weighting, df in [
            ("task", z),
            ("dataset", z.groupby(["dataset", "overlap_group"])[cols].mean().reset_index()),
        ]:
            a = df[df.overlap_group == "table23"]
            b = df[df.overlap_group == "other_dataset"]
            for k in cols:
                rows.append(
                    dict(
                        sample=label,
                        unit=weighting,
                        contrast=k,
                        n_table23=len(a),
                        n_other=len(b),
                        table23_reduction_pct=reduction(a[k].mean()),
                        other_reduction_pct=reduction(b[k].mean()),
                        contrast_pp=reduction(a[k].mean()) - reduction(b[k].mean()),
                        ratio_of_ratios_reduction_pct=reduction(a[k].mean() - b[k].mean()),
                    )
                )
    return d, pd.DataFrame(rows)


def score_support(p, leaderboard, metric):
    """Compare triplets up to the unknown normalising score, allowing both tables to round."""
    actual = leaderboard.loc[p.index, list(SIZES.values())].to_numpy()
    step = 10 ** (np.floor(np.log10(actual)) - 2)
    np.testing.assert_allclose(actual / step, np.rint(actual / step), atol=1e-8, rtol=0)
    # Round-to-nearest to 3 significant digits in the submission and 2 decimals in Table 23.
    # At powers of ten the lower half-step can be ten times smaller. None here.
    assert not np.isclose(actual / step, 100).any()
    out = pd.DataFrame(index=p.index)
    out["metric"] = metric
    for series in ("orig", "retrained"):
        published = p[[series + "_" + k for k in SIZES]].to_numpy()
        d = np.log(actual / published)
        out[series + "_rms_log"] = d.std(axis=1)
        for tag, err in [("strict", 0), ("rounding", step / 2), ("double_margin", step)]:
            et = 0.01 if tag == "double_margin" else 0.005
            lower = ((actual - err) / (published + et)).max(axis=1)
            upper = ((actual + err) / (published - et)).min(axis=1)
            out[series + "_" + tag] = lower <= upper
            if tag == "rounding":
                out[series + "_lower"] = lower
                out[series + "_upper"] = upper
    return out


def check_all_scores(bench, space, df):
    # Compare public triplets to retrained scores at stated resolution across all tasks.
    submitted = space.loc[bench.index, list(SIZES.values())].to_numpy()
    paper = bench[["benchmark_" + k for k in SIZES]].to_numpy()
    halfstep = 0.5 * 10 ** (np.floor(np.log10(submitted)) - 2)
    paper_step = 0.5 * 10 ** (np.floor(np.log10(paper)) - 2)
    s_low = ((submitted - halfstep) / (paper + paper_step)).max(axis=1)
    s_high = ((submitted + halfstep) / (paper - paper_step)).min(axis=1)
    df["rounding_support_benchmark"] = s_low <= s_high
    df["abs_log_disagreement"] = abs(df.difference)
    ans = df.groupby("overlap_group").agg(
        n=("difference", "size"),
        median_abs_log_difference=("abs_log_disagreement", "median"),
        compatible=("rounding_support_benchmark", "sum"),
    )
    return ans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/gift-public-scores"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    pdf = args.pdf or fetch(PDF, args.cache / "gift-v2.pdf")
    root = args.results or args.cache / REV
    if not args.results:
        for model in M:
            for name in ("config.json", "all_results.csv"):
                fetch(SPACE + model + "/" + name, root / model / name)
    bench, t23 = parse_paper(pdf)
    p = paper_checks(bench.join(t23, how="inner").copy())
    pc = p[~p.inconsistent]
    bench["overlap_group"] = np.select(
        [bench.index.isin(p.index), bench.dataset.isin(p.dataset)],
        ["table23", "same_source_unlisted"],
        default="other_dataset",
    )
    space, manifest = leaderboard(root)
    assert set(space.index) == set(bench.index)
    df, results = compare_public(bench, space, p[p.inconsistent].index)
    checks = check_all_scores(bench, space, df)
    print(checks.to_string())
    checks.to_csv(args.out / "consistency.csv", float_format="%.8g")
    _, t23_mape = parse_paper(pdf, "MAPE")
    board_mape = pd.DataFrame(
        {
            name: pd.read_csv(root / name / "all_results.csv").set_index("dataset")[
                "eval_metrics/MAPE[0.5]"
            ]
            for name in SIZES.values()
        }
    )
    support = pd.concat(
        [score_support(p, space, "CRPS"), score_support(t23_mape, board_mape, "MAPE")]
    )
    support["inconsistent_crps"] = support.index.isin(p[p.inconsistent].index)
    t = support[~support.inconsistent_crps]
    print(
        t.groupby("metric")[
            [
                "orig_strict",
                "orig_rounding",
                "retrained_rounding",
                "orig_double_margin",
                "retrained_double_margin",
            ]
        ]
        .sum()
        .to_string()
    )
    support.reset_index().to_csv(args.out / "rounding.csv", index=False, float_format="%.10g")
    assert df.overlap_group.value_counts().to_dict() == {
        "table23": 17,
        "other_dataset": 79,
        "same_source_unlisted": 1,
    }
    studies = [
        ("all", p),
        ("consistent", pc),
        ("omit_Seattle", p[p.dataset != "loop_seattle"]),
        ("omit_Seattle_m_dense", p[~p.dataset.isin(["loop_seattle", "m_dense"])]),
    ]
    studies.extend(p.groupby("dataset"))
    # Within data source and frequency matches, varying horizon only.
    th = p.groupby(["dataset", "freq"]).filter(lambda z: len(z) == 3)
    studies.extend(("matched_" + hz, th[th.horizon == hz]) for hz in HORIZONS)
    studies.extend(
        (
            "matched_consistent_" + hz,
            th[(th.horizon == hz) & ~((th.dataset == "loop_seattle") & (th.freq == "H"))],
        )
        for hz in HORIZONS
    )
    details = pd.DataFrame([summary(z, k) for k, z in studies])
    for name, result in [
        ("table23_comparisons", p.reset_index()),
        ("table23_summary", details),
        ("public_tasks", df.reset_index()),
        ("public_summary", results),
    ]:
        result.to_csv(args.out / (name + ".csv"), index=False, float_format="%.9g")
    with (args.out / "sources.json").open("w") as f:
        json.dump(
            {
                "paper": PDF,
                "sha256": sha256(pdf.read_bytes()).hexdigest(),
                "space": SPACE,
                "models": manifest,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(details.round(2).to_string(index=False))
    print(results.round(2).to_string(index=False))
    print(
        p.loc[
            p.reversal | p.inconsistent,
            [
                "orig_advantage",
                "retrained_advantage",
                "benchmark_advantage",
                "reversal",
                "clear_reversal",
                "inconsistent",
            ],
        ].round(2)
    )


if __name__ == "__main__":
    main()
