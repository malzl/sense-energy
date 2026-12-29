"""Builds the shorter version of the article (article_short.pdf) and its supplementary materials (supplements_short.pdf).

    .venv/bin/python build_short.py
Text: part1.tex, part2.tex (article), part3.tex (methods), supplement_more.tex (results moved out of the article and new checks).
Taken over: preamble, data availability and end matter of ../article_draft/main.tex, and the live supplements.tex with the EDITS below.
Tables with new scores come from ../private/baselines/test.csv (stronger_baselines.py) and ../six_models.csv. Nothing in the live article changes.
"""

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
HOME, LIVE = HERE.parent, HERE.parents[1] / "revision"
GRID = HOME / "private/baselines"
MAIN = dict(
    framework=1,
    data=2,
    realised=3,
    benchmark=4,
    sources=5,
    additions=6,
    extremes=7,
    vulnerability=8,
)
MORE = {
    "fig:moreerrors": 11,
    "fig:geography": 12,
    "fig:pastclimate": 13,
    "tab:settings": 24,
    "tab:newscores": 25,
    "tab:sixmodels": 26,
}
ABSTRACT = (
    "The National Health Service (NHS) is the largest public sector user of energy in the United Kingdom, and its hospitals must continue to operate in extreme heat and cold. "
    "However, little is known about how the electricity demand of different hospitals reacts to such weather. Here we combine 4.4 million half-hourly electricity readings from 77 NHS sites in England "
    "with weather, visits and national data on NHS buildings. Local temperature forecasts made the predictions of the most accurate forecast model better at all 77 sites. "
    "We then gave this model the weather of an extreme summer and an extreme winter. At only 25\\% of the sites, demand increased by less than 5\\% in both cases. "
    "The reaction to heat was not related to the reaction to cold, and the type and location of a site explained little of the differences. "
    "Across 2,573 NHS sites, hot days, old buildings with severe defects and vulnerable people rarely occurred together. Each hospital therefore needs its own assessment for heat and for cold."
)
NAMES = {
    "uni": "Meter readings",
    "calendar": "With calendar",
    "control": "With temperature forecast",
}


def once(text, old, new):
    assert text.count(old) == 1, (text.count(old), old[:90])
    return text.replace(old, new)


def scores():
    t = pd.read_csv(GRID / "test.csv")
    t = t[
        ~(t.arm + t.reference.fillna("")).str.contains("_large")
    ]  # the check with equal model size is only in the text
    return t[t.reference.isna()].set_index(["arm", "lead"]), t[t.reference.notna()].set_index(
        ["arm", "lead"]
    )


def signed(v, d=2):
    return f"$+{v:.{d}f}$" if round(v, d) >= 0 else f"$-{-v:.{d}f}$"


def change(r, d=2):
    s = lambda v: f"{v:.{d}f}".replace("-0." + "0" * d, "0." + "0" * d)  # noqa: E731
    return f"{signed(r.crps, d)} $[{s(r.crps_lo)}, {s(r.crps_hi)}]$"


def benchmark_row(s, arm, name):
    r = s.loc[arm, "week"]
    return (
        f"{name} & {s.loc[arm, 'day_1'].crps:.2f} & {s.loc[arm, 'day_7'].crps:.2f} & {r.crps:.2f} [{r.crps_lo:.2f}, {r.crps_hi:.2f}] & {r['tail']:.2f} [{r.tail_lo:.2f}, {r.tail_hi:.2f}]"
        f" & {r.error:.2f} & {r.inside:.2f} & {r.width:.2f}\\\\"
    )


def inputs_row(s, c):
    a, b = c.loc["calendar", "week"], c.loc["control", "week"]
    return f"LightGBM & {s.loc['uni', 'week'].crps:.2f} & {s.loc['calendar', 'week'].crps:.2f} & {change(a)} & {a.improved:.0f} & {s.loc['control', 'week'].crps:.2f} & {change(b)} & {b.improved:.0f}\\\\"


def table(caption, label, columns, head, rows, spec):
    return "\n".join(
        ["\\begin{table}[!ht]", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\centering\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\renewcommand{\\arraystretch}{1.1}",
         f"\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}}{spec}@{{}}}}", "\\toprule", head + "\\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular*}", "\\end{table}"]
    )  # fmt: skip


def settings_table():
    grid = {
        k: [json.loads(v) for v in (GRID / f"choose_{k}.jsonl").read_text().splitlines()]
        for k in NAMES
    }
    nine = {
        k: json.loads((GRID / f"quantiles_{k}.jsonl").read_text().splitlines()[-1]) for k in NAMES
    }
    best = {k: min(v, key=lambda r: r["crps"]) for k, v in grid.items()}
    rows = []
    for size, text in (
        ("small", "90 trees, 31 leaves"),
        ("middle", "400 trees, 63 leaves"),
        ("large", "1,000 trees, 127 leaves"),
    ):
        for site in (0, 1):
            for more in (0, 1):
                cells = []
                for k in NAMES:
                    r = [
                        x
                        for x in grid[k]
                        if (x["size"], x["site"], x["more"]) == (size, site, more)
                    ]
                    bold = r and r[0] is best[k] and nine[k]["crps"] >= best[k]["crps"]
                    cells.append(
                        "---"
                        if not r
                        else f"\\textbf{{{r[0]['crps']:.2f}}}"
                        if bold
                        else f"{r[0]['crps']:.2f}"
                    )
                rows.append(
                    f"{text if not (site or more) else ''} & {'yes' if site else 'no'} & {'yes' if more else 'no'} & "
                    + " & ".join(cells)
                    + "\\\\"
                )
        rows.append("\\addlinespace[2pt]")
    cells = [
        f"\\textbf{{{nine[k]['crps']:.2f}}}"
        if nine[k]["crps"] < best[k]["crps"]
        else f"{nine[k]['crps']:.2f}"
        for k in NAMES
    ]
    rows.append(
        "\\multicolumn{3}{@{}l}{Nine quantile models, best of these settings} & "
        + " & ".join(cells)
        + "\\\\"
    )
    return table(
        "\\textbf{Validation scores for the settings of LightGBM.} Mean weekly CRPS as a percentage of mean demand at 77 sites, for daily issues with all seven days between 1 February and 30 March 2025. "
        "Bold type shows the setting for the test. The first row shows the initial setting. More temperature inputs are the mean temperature of the 24 hours around the predicted half-hour, "
        "its change from the previous week and degrees above or below four limits. For the last row, we fitted nine quantiles directly and did not use the validation errors of a point forecast.",
        "tab:settings", None, "Size & Site input & More temperature inputs & " + " & ".join(NAMES.values()), rows, "lllrrr",
    )  # fmt: skip


def newscores_table(s, c):
    old = pd.read_csv(GRID / "published.csv")
    old = old[old.reference.isna() & old.lead.eq("week")].set_index("arm")
    k = (
        pd.read_csv(LIVE / "supplementary_data_2.csv")
        .query("service == 'All' and lead_window == 'week' and method == 'cpu_kde'")
        .iloc[0]
    )
    old.loc["kde", ["crps", "error", "inside"]] = k.crps_pct, k.mae_pct, k.coverage80_pct
    rows = []
    for arm, name in (
        ("kde", "Kernel density"),
        ("uni", "LightGBM, meter readings"),
        ("calendar", "LightGBM, with calendar"),
        ("control", "LightGBM, with temperature forecast"),
    ):
        r = s.loc[arm, "week"]
        before = f"{old.crps[arm]:.2f} & {old.error[arm]:.2f} & {old.inside[arm]:.1f}"
        rows.append(
            f"{name} & {before} & {r.crps:.2f} [{r.crps_lo:.2f}, {r.crps_hi:.2f}] & {r.error:.2f} & {r.inside:.1f}\\\\"
        )
    return table(
        "\\textbf{Test scores of LightGBM and the kernel density forecast before and after the selection of settings.} The scores are for the seven-day test at 77 sites (Table~\\paperref{tab:benchmark}). "
        "MAE is the mean absolute error of the median forecast. Coverage is the percentage of readings in the central 80\\% prediction interval. Brackets give 95\\% confidence intervals.",
        "tab:newscores", None, "& \\multicolumn{3}{c}{Initial settings} & \\multicolumn{3}{c}{Selected settings}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\nForecast & CRPS (\\%) & MAE (\\%) & Coverage & CRPS (\\%) & MAE (\\%) & Coverage", rows, "lrrrrrr",
    )  # fmt: skip


def sixmodels_table():
    t = pd.read_csv(HOME / "six_models.csv").set_index(["model", "scenario", "group"])
    names = dict(
        regression="Linear regression",
        lightgbm_chosen="LightGBM",
        timexer="TimeXer",
        chronos2="Chronos-2",
        base="Chronos-3 Base",
        large="Chronos-3 Large",
    )
    groups = ["All sites", "Acute hospitals", "Other inpatient sites", "Other clinical sites"]
    rows = []
    for m, n in names.items():
        cells = []
        for e in ("s2026", "w2010"):
            r = t.loc[m, e].loc[groups]
            v = r.iloc[0]
            cells += [
                f"{v.change:.1f}" + (f" [{v.lo:.1f}, {v.hi:.1f}]" if pd.notna(v.lo) else "")
            ] + [f"{x:.1f}" for x in r.change.iloc[1:]]
        rows.append(f"{n} & " + " & ".join(cells).replace("-", "$-$") + "\\\\")
    return table(
        "\\textbf{Change in demand on the hottest and coldest days with six models.} Mean change of the median forecast as a percentage of mean demand when the models receive the realised weather of the summer of 2026 or the winter of 2010 to 2011. "
        "Days are the hottest or coldest 5\\% of days at each site. Brackets give 95\\% confidence intervals. The coldest days come from three fortnights, which are too few for an interval. Linear regression and TimeXer used all daily issues, and the other models used every third issue.",
        "tab:sixmodels", None, "& \\multicolumn{4}{c}{Hottest days (\\%)} & \\multicolumn{4}{c}{Coldest days (\\%)}\\\\\n\\cmidrule(lr){2-5}\\cmidrule(l){6-9}\nModel & All sites & Acute & Inpatient & Clinical & All sites & Acute & Inpatient & Clinical", rows, "lrrrrrrrr",
    )  # fmt: skip


def input_rows(body, s, c):
    """The LightGBM rows of the table with further inputs (tab:moreinputs), selected settings."""
    for arm, base, start, d in (("solar", "control", "LightGBM & 12.50 & 12.47 &", 2), ("air", "control", "Air pollutants & 12.502 &", 3), ("pollen", "control", "Grass and birch pollen & 12.502 &", 3),
                                ("beds", "control", "Trust bed returns & 12.502 &", 3), ("joint", "control", "All three together & 12.502 &", 3), ("visits", "visit", "Earlier visits (LightGBM) & 11.711 &", 3)):  # fmt: skip
        line = [v for v in body.split("\n") if v.startswith(start)]
        assert len(line) == 1, (arm, line)
        r, name = c.loc[arm, "week"], start.split(" & ")[0]
        delta = (
            f"{signed(r.crps, d)} & ---"
            if arm == "visits"
            else change(r, d).replace(" $[", " & $[")
        )
        body = body.replace(
            line[0],
            f"{name} & {s.loc[base, 'week'].crps:.{d}f} & {s.loc[arm, 'week'].crps:.{d}f} & {delta} & {r.improved:.0f} of {r.sites:.0f}\\\\",
        )
    return body


def fill(t, s, c):
    t = re.sub(r"@@row:(\w+):([^@]*)@@", lambda m: benchmark_row(s, *m.groups()), t)
    t = t.replace("@@inputs_row@@", inputs_row(s, c) if "@@inputs_row@@" in t else "")
    t = re.sub(r"@@(\w+):(day_\d|week)@@", lambda m: f"{s.loc[m[1], m[2]].crps:.2f}", t)
    for name, make in (
        ("settings_table", settings_table),
        ("newscores_table", lambda: newscores_table(s, c)),
        ("sixmodels_table", sixmodels_table),
    ):
        if f"@@{name}@@" in t:
            t = t.replace(f"@@{name}@@", make())
    left = re.findall(r"@@[^@]*@@", t)
    if left:
        print("STILL OPEN:", left)
    return t


def numbers(preamble):
    """Display numbers of the two documents; the numbers of the live supplement stay."""
    a, b = (
        preamble.index("% References to the article"),
        preamble.index("% References to the supplementary materials"),
    )
    block = (
        "".join(f"\\DisplayNumber{{fig:{k}}}{{{v}}}\n" for k, v in MAIN.items())
        + "\\DisplayNumber{tab:benchmark}{1}\n\\DisplayNumber{tab:inputs}{2}\n\n"
    )
    preamble = preamble[:a] + "% References to the article\n" + block + preamble[b:]
    last = "\\DisplayNumber{tab:twotests}{23}\n"
    return once(
        preamble, last, last + "".join(f"\\DisplayNumber{{{k}}}{{{v}}}\n" for k, v in MORE.items())
    )


def article(s, c):
    d = (HOME / "article_draft/main.tex").read_text()
    head, rest = d.split("\\begin{document}")
    first, _ = rest.split("\\section{Main}")
    first = re.sub(
        r"(\\fontsize\{12\}\{17\}\\selectfont\\noindent ).*?(\\par\})",
        lambda m: m[1] + ABSTRACT + m[2],
        first,
        flags=re.S,
    )
    assert ABSTRACT in first
    end = d[d.index("\\section{Data availability}") :]
    end = once(end, "as four data files", "as five data files")
    end = once(
        end,
        "the changes with more inputs and the geographical comparisons.",
        "the changes with more inputs, the geographical comparisons and the scores of LightGBM and the kernel density forecast with the selected settings.",
    )
    body = "".join((HERE / f"part{k}.tex").read_text() for k in (1, 2, 3))
    return numbers(head) + "\\begin{document}" + first + fill(body, s, c) + end


# Edits of the live supplement: references to moved figures and tables, and the settings of LightGBM
EDITS = [
    ("in Fig.~\\paperref{fig:geography}a", "in Supplementary Fig.~\\ref{fig:geography}a"),
]


def supplement(s, c):
    t = (LIVE / "supplements.tex").read_text()
    head, body = t.split("\\begin{document}")
    title = re.search(
        r"\\newcommand\{\\PaperTitle\}\{.*\}", (HOME / "article_draft/main.tex").read_text()
    )[0]
    head = re.sub(r"\\newcommand\{\\PaperTitle\}\{.*\}", lambda _: title, numbers(head))
    for old, new in (("\\paperref{fig:benchmark}d", "\\paperref{fig:benchmark}e"), ("\\paperref{fig:benchmark}c", "\\paperref{fig:benchmark}b"), ("\\paperref{fig:errors}b,c", "\\paperref{fig:benchmark}c,d"), ("\\paperref{fig:errors}d", "\\paperref{fig:benchmark}f"),
                     ("\\paperref{fig:benchmark} and~\\paperref{fig:errors}", "\\paperref{fig:benchmark}"), ("\\paperref{tab:localweather}", "\\paperref{tab:inputs}")):  # fmt: skip
        assert old in body, old
        body = body.replace(old, new)
    body = re.sub(
        r"(Figs?\.)~\\paperref\{fig:geography\}", r"Supplementary \1~\\ref{fig:geography}", body
    )
    assert (
        "fig:errors" not in body
        and "tab:calendar" not in body
        and "\\paperref{fig:geography}" not in body
    ), re.findall(r".{60}(?:fig:errors|tab:calendar|paperref\{fig:geography).{10}", body)
    for old, new in (
        json.loads((HERE / "supplement_edits.json").read_text())
        if (HERE / "supplement_edits.json").exists()
        else []
    ):
        body = once(body, old, new)
    if all((k, "week") in c.index for k in ("solar", "air", "pollen", "beds", "joint", "visits")):
        body = input_rows(body, s, c)
    else:
        print("TABLE WITH FURTHER INPUTS NOT UPDATED")
    mark = "Contains modified Copernicus Climate Change Service information (ERA5 and CERRA)"
    a = body.index(mark)
    return (
        head
        + "\\begin{document}"
        + body[:a]
        + fill((HERE / "supplement_more.tex").read_text(), s, c)
        + body[a:]
    )


def data_file():
    """Supplementary Data 5: means over sites only, no single site."""
    t = pd.read_csv(GRID / "test.csv")
    few = t.arm.isin(["visit", "visits"])  # five fortnights, too few for intervals
    t.loc[few, [k for k in t if k.endswith(("_lo", "_hi"))]] = float("nan")
    names = dict(uni="LightGBM, meter readings", calendar="LightGBM, with calendar", calendar_large="LightGBM, with calendar, 1,000 trees", control="LightGBM, with temperature forecast", solar="LightGBM, irradiance forecast added",
                 air="LightGBM, air pollution forecast added", pollen="LightGBM, pollen forecast added", beds="LightGBM, hospital beds added", joint="LightGBM, air pollution, pollen and beds added",
                 visit="LightGBM, 31 sites in 2024", visits="LightGBM, 31 sites in 2024, earlier visits added", kde="Kernel density")  # fmt: skip
    t["arm"], t["reference"] = t.arm.map(names), t.reference.map(names)
    assert t.arm.notna().all()
    units = dict(
        crps="crps_pct",
        tail="twcrps95_pct",
        error="mae_pct",
        inside="coverage80_pct",
        width="width80_pct",
    )
    t = t.rename(
        columns={
            "arm": "model",
            "reference": "difference_from",
            "lead": "lead_window",
            "readings": "forecasts",
            "improved": "sites_improved",
            **units,
            **{
                k + e: v + n
                for k, v in units.items()
                for e, n in (("_lo", "_lo95"), ("_hi", "_hi95"))
            },
        }
    )
    t.to_csv(HERE / "supplementary_data_5.csv", index=False)


def compile_tex(job, out):
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        work = Path(tmp)
        shutil.copytree(LIVE / "figures", work / "figures")
        for f in (
            *(HOME / "figures/out").glob("art_*.pdf"),
            *(HOME / "figures/out").glob("short_*.pdf"),
        ):
            shutil.copy(f, work / "figures")
        for f in (HERE / f"{job}.tex", HERE / "references.bib", LIVE / "naturemagnourl.bst"):
            shutil.copy(f, work)
        tex = ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode", f"{job}.tex"]
        for command in (tex, ["bibtex", job], tex, tex, tex) if job == "main" else (tex, tex, tex):
            r = subprocess.run(command, cwd=work, capture_output=True, text=True, errors="replace")
            if command[0] == "bibtex":
                print(
                    "bibtex:",
                    [v for v in r.stdout.splitlines() if "arning" in v or "rror" in v] or "clean",
                )
        log = [
            v
            for v in r.stdout.splitlines()
            if re.match(r"!|Overfull|LaTeX Warning|Package .* Warning", v) or "Float too large" in v
        ]
        print(
            job,
            "|",
            "\n".join(log[:25]) or "no warnings",
            "|",
            next((v for v in r.stdout.splitlines() if "Output written" in v), "no output"),
        )
        shutil.copy(work / f"{job}.pdf", HERE / out)


def main():
    s, c = scores()
    data_file()
    (HERE / "main.tex").write_text(article(s, c))
    (HERE / "supplements.tex").write_text(supplement(s, c))
    shutil.copy(HOME / "article_draft/references.bib", HERE / "references.bib")
    print("abstract", len(ABSTRACT.replace("\\", "").split()), "words")
    compile_tex("main", "article_short.pdf")
    compile_tex("supplements", "supplements_short.pdf")


if __name__ == "__main__":
    main()
