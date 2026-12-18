"""Populate ICML tables from logged aggregate CSVs only.

Use --preview [NAME ...] to print complete tabulars without editing any files.
In each manuscript tabular put "% START name" and "% END name" on their own
lines between the top and bottom rules. The block includes the column
headings and midrule. To test a populated manuscript use --check.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from statistics import stdev

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "paper"
OUT = ROOT / "results/experiments/icml_2027"
FINAL = OUT / "evaluation"
PANELS = ("sense", "uci", "noaa")
PUBLIC = ("entsoe", "ercot")
LABEL = {"sense": "SENSE", "uci": "UCI", "noaa": "NOAA", "entsoe": "ENTSO-E", "ercot": "ERCOT"}
PASSES = (1, 4, 16)
PLANS = (137, 269, 521)
PLAN_REVISIONS = ("revision_prior_early", "revision_exact_early", "revision_exact_late")
ARMS = {
    "prior_early": ("Prior", "E"),
    "exact_early": ("Exact", "E"),
    "prior_late": ("Prior", "L"),
    "exact_late": ("Exact", "L"),
}
METRICS = {"crps": "CRPS", "mae": "MAE", "coverage": "Cov.", "width": "Width"}
METHODS = ("negative_loss", "relative_loss", "revision", "net_revision")
SAMPLES = {
    "all_frozen": "All",
    "trial_frozen": "Trial",
    "transfer_frozen": "Held, frozen",
    "transfer_adapted": "Held, adapted",
    "transfer_frozen_minus_adapted": "Held, F$-$A",
}


class Table:
    def __init__(self, columns, header):
        self.columns = columns
        self.header = header
        self.rows = []

    def add(self, *cells):
        if len(cells) != len(self.columns):
            raise ValueError(f"Incorrect row length for {self.header}")
        self.rows.append(tuple(map(str, cells)))

    def block(self):
        if not self.rows or self.header.count("&") + 1 != len(self.columns):
            raise ValueError(f"Missing rows or wrong column count for {self.header}")
        lines = [self.header + r" \\", r"\midrule"]
        previous = None
        for row in self.rows:
            if previous is not None and row[0] != previous:
                lines.append(r"\addlinespace[2pt]")
            cells = row if row[0] != previous else ("", *row[1:])
            lines.append(" & ".join(cells) + r" \\")
            previous = row[0]
        return "\n".join(lines)

    def preview(self, name):
        block = self.block()
        print(
            f"% {name} | rows={len(self.rows)} | longest line={max(map(len, block.splitlines()))}"
        )
        print(r"\begin{tabular}{@{}" + self.columns + r"@{}}")
        print(r"\toprule")
        print(f"% START {name}\n{block}\n% END {name}")
        print("\\bottomrule\n\\end{tabular}\n")


def templates():
    aux = "MAE E & MAE L & Cov. E & Cov. L & Width E & Width L"
    auc = "Loss E & Rel. E & Rev. E & Net E & Loss L & Rel. L & Rev. L & Net L"
    pilot = r"CRPS & Gain (\%) [95\%] & Pinball & MAE & Cov. & Width & First & Last"
    return {
        "primary": Table(
            "lllrrrrr",
            r"Source & Labels & Train & Early & Late & $R$ [95\% interval] & Gain (\%) & $C$ [95\% interval]",
        ),
        "revisions": Table(
            "lrllrrrrr",
            r"Source & Pass & Labels & Train & Early & Late & $R$ [95\%] & Gain (\%) [95\%] & S,G",
        ),
        "components": Table(
            "lrlrrrr", r"Source & Pass & Score & $D_E$ [95\%] & $D_L$ [95\%] & $C$ [95\%] & S,G"
        ),
        "plans": Table(
            "lrrrrrrrrrr",
            r"Source & Pass & Plan & $R_{PE}$ & $R_{XE}$ & $R_{XL}$ & $D_E$ [95\%] & $D_L$ [95\%] & $C$ [95\%] & S,G & MAE $C$",
        ),
        "allocation": Table(
            "lrrrrr",
            r"Source & Pass & $R_{PE}$ & $R_{XE}$ & $R_{XL}$ & $C$",
        ),
        "secondary": Table("lrllrrrrrr", "Source & Pass & Labels & Train & " + aux),
        "advantage": Table(
            "lrlrrr", r"Source & Pass & Train & At E [95\%] & At L [95\%] & Difference [95\%]"
        ),
        "reference": Table(
            "llrrrrrrr",
            r"Source & Sample & Cases & S & G & Dates & Early [95\%] & Late [95\%] & $R$ [95\%]",
        ),
        "reference_aux": Table("llrrrrrr", "Source & Sample & " + aux),
        "diagnostics": Table("lrrrrrrrrrr", "Source & Pass & Plan & " + auc),
        "offsets": Table("lrlrrrrrrrr", "Source & Pass & Shift & " + pilot),
        "fixed": Table("lrlrrrrrrrr", "Source & Seed & Copies & " + pilot),
        "origins": Table(
            "lrllrrrrrr",
            r"Source & Pass & Labels & Train & E & $+1$ & $+7$ & L & Gain (\%) [95\%] & $D_E$ [95\%]",
        ),
        "crops": Table(
            "lrlrrrrrr",
            r"Source & Pass & Origin & Prior E & Exact E & Gain E (\%) [95\%] & Prior L & Exact L & Gain L (\%) [95\%]",
        ),
        "alternate": Table(
            "lrllrrrr", r"Source & Pass & Labels & Train & E & L & Gain (\%) [95\%] & $D$ [95\%]"
        ),
        "withheld": Table(
            "lrllrrrrrr",
            r"Source & Pass & Labels & Train & Early & Masked & Late & Timing [95\%] & Reveal [95\%] & $R$ [95\%]",
        ),
        "pilot_auc": Table("llrrrrrrrrr", "Source & Model & Pass & " + auc),
        "schedule": Table(
            "lrlrrrr",
            r"Source & Pass & Schedule & $R_P$ & $R_X$ & $D$ [95\%] & Mean $|D_i|$ [95\%]",
        ),
        "attenuation": Table(
            "lrllrr",
            r"Source & Pass & First & Second & Change in $D$ [95\%] & Change in mean $|D_i|$ [95\%]",
        ),
        "adaptation": Table(
            "llrlrrrr",
            r"Source & Parameters & Pass & Issue & $PE$ & $XE$ & $PL$ & $XL$",
        ),
        "reference3": Table(
            "lllrrrrr",
            r"Source & Target & Issue & Original & $PE$ & $XE$ & $PL$ & $XL$",
        ),
        "chronos": Table(
            "llrrrrrrrrr",
            r"Source & Target & Pass & $R_{PE}$ & $R_{XE}$ & $R_{PL}$ & $R_{XL}$ & $C$ [95\% interval] & $C_1$ & $C_2$ & $C_3$",
        ),
        "aligned": Table(
            "llrllrrrr",
            r"Source & Panel & Days & Reference & Alternative & $D$ [95\% interval] & Draw 1 & Draw 2 & Draw 3",
        ),
        "whole": Table(
            "llllrrrrrrr",
            r"Source & Panel & Train & Targets & E & L & $R$ [95\%] & $D$ [95\%] & 1091 & 2003 & 3121",
        ),
    }


def index(path, keys):
    """Keep row keys explicit. Never choose between duplicate comparisons."""
    lookup = {}
    with path.open(encoding="utf-8", newline="") as src:
        for row in csv.DictReader(src):
            key = tuple(row[k] for k in keys.split())
            if key in lookup:
                raise ValueError(f"Duplicate result in {path.name}")
            lookup[key] = row

    def get(*values):
        key = tuple(map(str, values))
        if key not in lookup:
            raise ValueError(f"Missing comparison in {path.name}: {key}")
        return lookup[key]

    return get


def number(value, factor=1, digits=2):
    x = float(value) * factor
    if not math.isfinite(x):
        raise ValueError("Nonfinite quantity")
    # Preserve the sign of a very small nonzero interval endpoint.
    if x and round(x, digits) == 0:
        digits = min(6, max(digits, math.ceil(-math.log10(abs(x)))))
    return f"{x:z.{digits}f}"


def cell(row, factor=1, *, key="estimate", digits=2, interval=False):
    v = number(row[key], factor, digits)
    if interval:
        if float(row["low"]) > float(row["high"]):
            raise ValueError("Reversed interval")
        lo, hi = (number(row[k], factor, digits) for k in ("low", "high"))
        v += rf"\;[{lo},{hi}]"
    return "$" + v + "$"


def ci(row, factor=1):
    return cell(row, factor, interval=True)


def gain(row):
    check_gain(row["baseline"], row["avg"], row["gain"])
    return cell(row, key="gain", digits=1, interval=True)


def check_gain(before, after, gain_pct):
    expected = 100 * (1 - float(after) / float(before))
    if not math.isclose(expected, float(gain_pct), abs_tol=1e-8):
        raise ValueError("Inconsistent percentage reduction")


def counts(row):
    return f"{int(row['positive_series'])}, {int(row['positive_groups'])}"


def secondary(src, get):
    return [
        cell(get(m, o), 100 if m == "coverage" or src != "noaa" else 1)
        for m in ("mae", "coverage", "width")
        for o in ("early", "late")
    ]


def auc(get, *keys):
    return [
        cell(get(*keys, origin, method), key="auc", digits=3)
        for origin in ("early", "late")
        for method in METHODS
    ]


def confirm(t, src):
    data = index(FINAL / f"{src}_contrast.csv", "seed dose metric contrast")
    diagnostics = index(FINAL / f"{src}_diagnostics.csv", "seed dose target method")
    s, scale = LABEL[src], 1 if src == "noaa" else 100
    for d in PASSES:

        def avg(name, metric="crps", dose=d):
            return data("mean", dose, metric, name)

        for arm, labels in ARMS.items():
            early, late = (avg(f"{arm}_{o}_score") for o in ("early", "late"))
            revision = avg("revision_" + arm)
            pct = avg(arm, "crps_revision_pct")
            check_gain(early["estimate"], late["estimate"], pct["estimate"])
            values = [cell(early, scale), cell(late, scale), ci(revision, scale)]
            if d == 16:
                c = ci(avg("interaction"), scale) if arm == "prior_early" else ""
                t["primary"].add(s, *labels, *values, cell(pct, digits=1), c)
            t["revisions"].add(
                s, d, *labels, *values, cell(pct, digits=1, interval=True), counts(revision)
            )
            aux = secondary(src, lambda m, o, a=arm, get=avg: get(f"{a}_{o}_score", m))
            t["secondary"].add(s, d, *labels, *aux)

        for metric, title in METRICS.items():
            k = 100 if metric == "coverage" else scale
            rows = [
                avg(name, metric) for name in ("early_difference", "late_difference", "interaction")
            ]
            t["components"].add(s, d, title, *(ci(row, k) for row in rows), counts(rows[-1]))
        for side, early, late, difference in (
            ("E", "early_advantage", "early_advantage_later", "early_difference"),
            ("L", "late_advantage_earlier", "late_advantage", "late_difference"),
        ):
            t["advantage"].add(s, d, side, *(ci(avg(k), scale) for k in (early, late, difference)))
        t["advantage"].add(s, d, "Exact L$-$E", "--", "--", ci(avg("exact_difference"), scale))
        estimates = []
        for plan in PLANS:
            revisions = [data(plan, d, "crps", name) for name in PLAN_REVISIONS]
            c = data(plan, d, "crps", "interaction")
            estimates.append([float(row["estimate"]) for row in (*revisions, c)])
            parts = [ci(data(plan, d, "crps", k + "_difference"), scale) for k in ("early", "late")]
            mae = cell(data(plan, d, "mae", "interaction"), scale)
            levels = [cell(row, scale) for row in revisions]
            t["plans"].add(s, d, plan, *levels, *parts, ci(c, scale), counts(c), mae)
            t["diagnostics"].add(s, d, plan, *auc(diagnostics, plan, d))
        # Monte Carlo SE of each mean over independent assignments, using
        # sample variance (n - 1) and the original unrounded CRPS estimates.
        errors = [stdev(col) / math.sqrt(len(col)) for col in zip(*estimates, strict=True)]
        t["allocation"].add(s, d, *(number(x, scale, digits=4) for x in errors))


def reference(t, src):
    data = index(FINAL / f"{src}_reference.csv", "sample metric origin")
    scale = 1 if src == "noaa" else 100
    for key, label in SAMPLES.items():
        if src in PUBLIC and key != "all_frozen":
            continue
        if src == "noaa" and key.startswith("transfer"):
            continue
        row = data(key, "crps", "revision")
        sizes = [int(row[k]) for k in ("cases", "series", "groups", "dates")]
        values = [ci(data(key, "crps", o), scale) for o in ("early", "late")]
        t["reference"].add(LABEL[src], label, *sizes, *values, ci(row, scale))
        aux = secondary(src, lambda m, o, sample=key: data(sample, m, o))
        t["reference_aux"].add(LABEL[src], label, *aux)


def shifts(t, src):
    def add(name, label, arm, get, *prefix):
        crps = get(*prefix, arm, "prior", "crps")
        relative = "--" if arm == "prior" or label == "--" else gain(crps)
        other = [
            cell(get(*prefix, arm, "prior", m), 100, key="avg")
            for m in ("pinball", "mae", "coverage", "width", "crps_first", "crps_last")
        ]
        t[name].add(
            LABEL[src],
            label,
            offsets[arm] if name == "offsets" else copies[arm],
            cell(crps, 100, key="avg"),
            relative,
            *other,
        )

    offsets = {
        "frozen": "Frozen",
        "prior": "$-399$",
        "earlier": "$-63$",
        "exact": "0",
        "one": "$+1$",
        "fifteen": "$+15$",
        "patch": "$+16$",
        "context": "$+63$",
    }
    copies = {
        "frozen": "Frozen",
        "other_groups": "Held",
        "prior": "0",
        "once": "1",
        "four": "4",
        "sixteen": "16",
    }
    get = index(OUT / f"exposure_{src}_103_0.0001.csv", "dose arm reference metric")
    # Frozen has one level. Its gain against the earlier arm changes with the
    # number of updates to that arm and has no single value here.
    add("offsets", "--", "frozen", get, 1)
    for d in PASSES:
        for arm in offsets:
            if arm != "frozen":
                add("offsets", d, arm, get, d)
    for seed in (103, 226):
        get = index(OUT / f"fixed_{src}_{seed}_0.0001.csv", "arm reference metric")
        for arm in copies:
            add("fixed", seed, arm, get)


def matched(t, src, alternate):
    if alternate:
        name, model, metric, origins = "alternate", "TTM", "mae", (0, 15)
        pilot, check = f"alternate_{src}", f"alternate_audit_{src}"
    else:
        name, model, metric, origins = "origins", "Bolt", "crps", (0, 1, 7, 15)
        pilot, check = f"origins_{src}_103_0.0001", f"audit_{src}_103_0.0001"
    get = index(OUT / (pilot + ".csv"), "dose metric arm origin ref ref_origin")
    audit = index(OUT / (check + ".csv"), "dose target method")
    for d in PASSES:
        t["pilot_auc"].add(LABEL[src], model, d, *auc(audit, d))
        for arm, labels in {"frozen": ("Frozen", "--"), **ARMS}.items():
            if arm == "frozen" and d != 1:
                continue
            late = get(d, metric, arm, 15, arm, 0)
            levels = [cell(late, 100, key="baseline")]
            levels.extend(cell(get(d, metric, arm, o, arm, 0), 100, key="avg") for o in origins[1:])
            effect = ""
            if arm == "exact_early" or (alternate and arm == "exact_late"):
                row = get(d, "interaction", arm, 0, arm.replace("exact", "prior"), 15)
                effect = cell(row, 100, key="avg", interval=True)
            t[name].add(
                LABEL[src], "--" if arm == "frozen" else d, *labels, *levels, gain(late), effect
            )


def crops(t, src):
    get = index(OUT / f"crops_{src}_103_0.0001.csv", "dose metric arm ref origin")
    for d in (4, 16):
        for policy, label in (("fixed", "Fixed"), ("random", "Random"), ("all", "Rotating")):
            levels = []
            for origin in (0, 15):
                a = get(d, "crps", "exact_" + policy, "prior_" + policy, origin)
                levels.extend((cell(a, 100, key="baseline"), cell(a, 100, key="avg"), gain(a)))
            t["crops"].add(LABEL[src], d, label, *levels)


def withheld(t, src):
    """Split revisions while checking both endpoints against the matched pilot."""
    tag = f"{src}_103_0.0001.csv"
    get = index(OUT / ("withheld_" + tag), "dose arm")
    pilot = index(OUT / ("origins_" + tag), "dose metric arm origin ref ref_origin")
    stages = ("early", "masked", "late", "timing", "reveal", "total")

    def check(a, b):
        if not math.isclose(float(a), float(b), abs_tol=1e-10):
            raise ValueError(f"{src} withheld endpoint or decomposition mismatch")

    for d in (0, *PASSES):
        labels = {**ARMS, "interaction": ("$C$", "--")} if d else {"frozen": ("Frozen", "--")}
        for arm, pair in labels.items():
            row = get(d, arm)
            values = {}
            for key in stages:
                triple = [float(row[key + suffix]) for suffix in ("", "_low", "_high")]
                if not all(map(math.isfinite, triple)) or triple[1] > triple[2]:
                    raise ValueError("Invalid withheld interval")
                values[key] = triple[0]
            check(values["timing"], values["early"] - values["masked"])
            check(values["reveal"], values["masked"] - values["late"])
            check(values["total"], values["timing"] + values["reveal"])
            if arm == "interaction":
                for key in stages:
                    check(
                        row[key],
                        sum(
                            sign * float(get(d, a)[key])
                            for a, sign in zip(ARMS, (1, -1, -1, 1), strict=True)
                        ),
                    )
                levels = ["", "", ""]
            else:
                matched_row = pilot(d or 1, "crps", arm, 15, arm, 0)
                check(row["early"], matched_row["baseline"])
                check(row["late"], matched_row["avg"])
                levels = [cell(row, 100, key=k) for k in stages[:3]]
            differences = [
                ci(dict(estimate=row[k], low=row[k + "_low"], high=row[k + "_high"]), 100)
                for k in stages[3:]
            ]
            t["withheld"].add(LABEL[src], d or "--", *pair, *levels, *differences)


def schedule_report(t, src):
    get = index(OUT / f"crop_contrasts_{src}.csv", "dose metric contrast schedule reference")
    schedule = {"fixed": "Fixed", "random": "Random", "rotation": "Rotating"}
    for d in (4, 16):
        for i, (name, label) in enumerate(schedule.items()):

            def at(metric, ref="none", name=name, d=d):
                return get(d, "crps", metric, name, ref)

            p, x, delta, absolute = (at(k) for k in ("R_prior", "R_exposed", "D", "abs_D"))
            assert (
                abs(float(p["estimate"]) - float(x["estimate"]) - float(delta["estimate"])) < 1e-8
            )
            assert float(absolute["estimate"]) + 1e-8 >= abs(float(delta["estimate"]))
            t["schedule"].add(
                LABEL[src], d, label, cell(p, 100), cell(x, 100), ci(delta, 100), ci(absolute, 100)
            )
            for other, title in list(schedule.items())[i + 1 :]:
                values = []
                for k, ct in [("D", "attenuation"), ("abs_D", "abs_attenuation")]:
                    v = at(ct, other)
                    assert (
                        abs(
                            float(at(k)["estimate"])
                            - float(get(d, "crps", k, other, "none")["estimate"])
                            - float(v["estimate"])
                        )
                        < 1e-8
                    )
                    values.append(ci(v, 100))
                t["attenuation"].add(LABEL[src], d, label, title, *values)


def whole_report(t, src):
    get = index(OUT / f"sparse_{src}.csv", "sample origin policy seed")
    for panel, desc in [("focal", "Selected"), ("all", "All")]:
        for origin, tag in [("early", "E"), ("late", "L"), ("contiguous", "63")]:
            for policy, short in [
                ("prior", "None"),
                ("once", "1"),
                ("four", "4"),
                ("sparse", "16"),
                ("all", "Full"),
            ]:
                if (origin != "early" and policy in ["once", "four"]) or (
                    origin == "contiguous" and policy == "all"
                ):
                    continue
                v = get(panel, origin, policy, "mean")
                runs = [get(panel, origin, policy, k) for k in (1091, 2003, 3121)]
                assert (
                    int(v["n"])
                    == {"sense": {"all": 595, "focal": 54}, "uci": {"all": 768, "focal": 64}}[src][
                        panel
                    ]
                )
                for a in [v, *runs]:
                    assert abs(float(a["early"]) - float(a["late"]) - float(a["revision"])) < 1e-8
                    ref = get(panel, origin, "prior", a["seed"])
                    assert (
                        abs(float(ref["revision"]) - float(a["revision"]) - float(a["difference"]))
                        < 1e-8
                    )
                assert (
                    abs(float(v["revision"]) - sum(float(a["revision"]) for a in runs) / 3) < 1e-8
                )
                r = []
                for k in ("revision", "difference"):
                    r.append(
                        ci({"estimate": v[k], "low": v[k + "_low"], "high": v[k + "_high"]}, 100)
                    )
                t["whole"].add(
                    LABEL[src],
                    desc,
                    tag,
                    short,
                    cell(v, 100, key="early"),
                    cell(v, 100, key="late"),
                    r[0],
                    r[1] if policy != "prior" else "--",
                    *(cell(a, 100, key="revision") for a in runs),
                )


def adaptation_report(t, src):
    get = index(OUT / "model_selection" / f"{src}.csv", "seed dose origin method arm")
    for d in PASSES:
        for method, label in [
            ("full-frozen", "All $-$ fixed"),
            ("head-frozen", "Output $-$ fixed"),
            ("full-head", "All $-$ output"),
        ]:
            for o, issue in [("early", "E"), ("late", "L")]:
                cells = []
                for arm in ("prior_early", "exact_early", "prior_late", "exact_late"):
                    a, b = method.split("-")
                    row = get("mean", d, o, method, arm)
                    ref = get("mean", d, o, b, arm)
                    alt = get("mean", d, o, a, arm)
                    assert abs(float(row["mean"]) - float(alt["mean"]) + float(ref["mean"])) < 1e-8
                    assert int(row["series"]) == {"sense": 55, "uci": 64}[src]
                    cells.append(cell(row, 100, key="mean", interval=True))
                t["adaptation"].add(LABEL[src], label, d, issue, *cells)


def chronos_report(t, src):
    get = index(OUT / f"chronos3_{src}.csv", "seed dose task stat")
    ref = index(OUT / f"reference3_{src}.csv", "task stat")
    for task, label in [("steps", "Steps"), ("mean", "Total"), ("peak", "Peak")]:
        for h in ("E", "L"):
            original = ref(task, h)
            vals = [get("mean", 16, task, k + "_" + h) for k in ("PE", "XE", "PL", "XL")]
            assert all(int(x["cases"]) == int(original["cases"]) for x in vals)
            t["reference3"].add(
                LABEL[src], label, h, cell(original, 100), *[cell(v, 100) for v in vals]
            )
    for task, label in [("steps", "Steps"), ("mean", "Total"), ("peak", "Peak")]:
        for d in PASSES:
            rows = [get("mean", d, task, k) for k in ("PE", "XE", "PL", "XL")]
            for k, row in zip(("PE", "XE", "PL", "XL"), rows, strict=True):
                a, b = (float(get("mean", d, task, f"{k}_{h}")["estimate"]) for h in ("E", "L"))
                assert abs(a - b - float(row["estimate"])) < 1e-8
            mean = get("mean", d, task, "C")
            v = [float(r["estimate"]) for r in rows]
            run = [get(seed, d, task, "C") for seed in (137, 269, 521)]
            assert abs(float(mean["estimate"]) - (v[0] - v[1] - v[2] + v[3])) < 1e-8
            assert abs(float(mean["estimate"]) - sum(float(r["estimate"]) for r in run) / 3) < 1e-8
            t["chronos"].add(
                LABEL[src],
                label,
                d,
                *[cell(r, 100) for r in rows],
                ci(mean, 100),
                *[cell(r, 100) for r in run],
            )


def aligned_report(t, src):
    get = index(OUT / f"aligned_{src}.csv", "group base variant")
    for group, panel in [("selected", "Selected"), ("remaining", "Other"), ("all", "All")]:
        n = {"sense": 588, "uci": 768}[src]
        sites = {"sense": 54, "uci": 64}[src]
        for base, alt, left, right in [
            ("off", "exact_off", "Earlier", "Target"),
            ("off", "placebo", "Earlier", "Placebo"),
            ("placebo", "exact_off", "Placebo", "Target"),
            ("aligned", "exact_aligned", "Matched", "Target"),
        ]:
            v = get(group, base, alt)
            days = {"selected": sites, "remaining": n - sites, "all": n}[group]
            assert int(v["n"]) == days and int(v["sites"]) == sites
            values = [float(v[f"s{s}"]) for s in (1091, 2003, 3121)]
            assert abs(float(v["estimate"]) - sum(values) / 3) < 1e-8
            t["aligned"].add(
                LABEL[src],
                panel,
                days,
                left,
                right,
                ci(v, 100),
                *[f"${number(value, 100)}$" for value in values],
            )
        off = float(get(group, "off", "exact_off")["estimate"])
        place = float(get(group, "off", "placebo")["estimate"])
        diff = float(get(group, "placebo", "exact_off")["estimate"])
        assert abs(off - place - diff) < 1e-8


def generate(preview=False):
    tables = templates()
    for src in PANELS:
        if preview and not (FINAL / f"{src}.json").exists():
            print(f"% INCOMPLETE preview omits {src} evaluation")
            continue
        confirm(tables, src)
        reference(tables, src)
    for src in PUBLIC:
        reference(tables, src)
    for src in ("sense", "uci"):
        if not preview or (OUT / f"crop_contrasts_{src}.csv").exists():
            schedule_report(tables, src)
        if not preview or (OUT / f"sparse_{src}.csv").exists():
            whole_report(tables, src)
        if not preview or (OUT / f"aligned_{src}.csv").exists():
            aligned_report(tables, src)
        if not preview or (OUT / f"chronos3_{src}.csv").exists():
            chronos_report(tables, src)
        if not preview or (OUT / "model_selection" / f"{src}.csv").exists():
            adaptation_report(tables, src)
        shifts(tables, src)
        matched(tables, src, False)
        matched(tables, src, True)
        crops(tables, src)
        if preview and not (OUT / f"withheld_{src}_103_0.0001.csv").exists():
            print(f"% INCOMPLETE preview omits {src} withheld pilot")
            continue
        withheld(tables, src)
    return tables


def replace(text, tables, seen):
    """Reject malformed or repeated markers before writing any file."""
    result = []
    active = None
    for line in text.splitlines(keepends=True):
        marker = re.fullmatch(r"% (START|END) (\w+)", line.strip())
        if marker:
            action, name = marker.groups()
            if name not in tables:
                raise ValueError(f"Unknown table {name}")
            if action == "START":
                if active or name in seen:
                    raise ValueError(f"Nested or duplicate block {name}")
                active = name
                seen.add(name)
                result.extend((line, tables[name].block() + "\n"))
            elif active == name:
                active = None
                result.append(line)
            else:
                raise ValueError(f"Unmatched end {name}")
        elif not active:
            result.append(line)
    if active:
        raise ValueError(f"Missing end {active}")
    return "".join(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", nargs="*", metavar="NAME")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    tables = generate(preview=args.preview is not None)
    if args.preview is not None:
        for name in args.preview or tables:
            if name not in tables:
                parser.error(f"unknown table {name}")
            if tables[name].rows:
                tables[name].preview(name)
            else:
                print(f"% {name} has no available rows yet")
                print(tables[name].header)
        return
    seen = set()
    changed = {}
    for filename in ("main.tex", "supplements.tex"):
        path = PAPER / filename
        source = path.read_text(encoding="utf-8")
        new = replace(source, tables, seen)
        if new != source:
            changed[path] = new
    if missing := tables.keys() - seen:
        parser.error("missing table markers: " + ", ".join(sorted(missing)))
    if args.check and changed:
        parser.error("stale tables in " + ", ".join(p.name for p in changed))
    for path, text in changed.items():
        path.write_text(text, encoding="utf-8")
    print(f"{len(seen)} tables checked, {len(changed)} files updated")


if __name__ == "__main__":
    main()
