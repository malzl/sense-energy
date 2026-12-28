"""Every change to the article and supplement for the new Fig. 3, SARIMA and TimeXer.

Part 1 is ready now and marks the TimeXer scores as pending. Part 2 fills them in.
Each edit names the exact passage it replaces and stops if that passage is not
there exactly once, so a later edit by someone else is never overwritten.
Numbers come from the two result tables in `data/`.
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
GRID = json.loads((HERE / "data/grid.json").read_text())


def swap(tex, old, new, count=1):
    if tex.count(old) != count:
        raise ValueError(f"Expected {count}, found {tex.count(old)}: {old[:90]}")
    return tex.replace(old, new)


def between(tex, start, end, new):
    """Replace from `start` up to, not including, `end`."""
    assert tex.count(start) == 1, start
    i = tex.index(start)
    return tex[:i] + new + tex[tex.index(end, i) :]


def bench():
    s = pd.read_csv(HERE / "data/benchmark_added.csv")
    return s[s.method.eq("timexer_history")].set_index(["service", "lead_window"])


def inputs():
    s = pd.read_csv(HERE / "data/inputs_added.csv")
    return s.set_index(["run", "service", "lead_window"])


def table_row():
    b = bench().loc["All"]
    w = b.loc["week"]
    return (
        rf"TimeXer & {b.crps_pct['day_1']:.2f} & {b.crps_pct['day_7']:.2f} "
        f"& {w.crps_pct:.2f} [{w.crps_lo95:.2f}, {w.crps_hi95:.2f}] "
        f"& {w.twcrps95_pct:.2f} [{w.twcrps95_lo95:.2f}, {w.twcrps95_hi95:.2f}] "
        f"& {w.mae_pct:.2f} & {w.coverage80_pct:.2f} & {w.width80_pct:.2f}" + "\\\\\n"
    )


def input_row(run):
    r = inputs().loc[(f"timexer_{run}", "All", "week")]
    return (
        f"TimeXer & {r.reference_crps_pct:.2f} & {r.crps_pct:.2f} & ${r.difference_pp:+.2f}$ "
        f"& $[{r.difference_lo95:.2f}, {r.difference_hi95:.2f}]$ "
        f"& {r.sites_improved} of {r.sites}" + "\\\\\n"
    )


PENDING1 = "% TimeXer row, scores pending\nTimeXer & \\multicolumn{7}{c}{scores pending}\\\\\n"
PENDING2 = "% TimeXer row, scores pending\nTimeXer & \\multicolumn{5}{c}{scores pending}\\\\\n"


def caption(name):
    return (HERE / f"captions/{name}.tex").read_text().strip() + "\n"


def numbering(tex):
    """The calendar table becomes Table 2, in the preambles of both documents."""
    return swap(
        tex,
        "\\DisplayNumber{tab:temperature}{2}\n\\DisplayNumber{tab:window}{3}\n",
        "\\DisplayNumber{tab:calendar}{2}\n\\DisplayNumber{tab:temperature}{3}\n"
        "\\DisplayNumber{tab:window}{4}\n",
    )


def numbering_settings(tex):
    """The transformer settings become Supplementary Table 13, in both preambles."""
    return swap(
        tex,
        "\\DisplayNumber{tab:windowchecks}{12}\n",
        "\\DisplayNumber{tab:windowchecks}{12}\n\\DisplayNumber{tab:transformer}{13}\n",
    )


def figure_and_table(tex):
    """Fig. 3 as a, b and a placeholder. Panel e becomes Table 2 with its marked score rows."""
    start = tex.index("% Scores 3e begin")
    end = tex.index("% Scores 3e end") + len("% Scores 3e end\n")
    rows = tex[start:end]
    figure = (
        "\\begin{figure}[p]\n"
        "\\panelrow{\\panel{a}{benchmark_crps}\\hfill\\panel{b}{benchmark_mae}}\n"
        "\\panelrow{\\panel{c}{benchmark_placeholder}}\n"
        + caption("fig3_part1")
        + "\\label{fig:benchmark}\n\\end{figure}\n"
    )
    first = "\\begin{figure}[p]\n\\panelrow{\\panel{a}{fig4a_crps}}\n"
    tex = between(tex, first, "\n\\begin{figure}[p]\n\\panelrow{\\panel{a}{fig5a_kw}", figure)
    table = (
        "\\begin{table}[!ht]\n"
        + caption("table_calendar_part1")
        + "\\label{tab:calendar}\n\\centering\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
        "\\renewcommand{\\arraystretch}{1.13}\n"
        "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lrrrrr@{}}\n\\toprule\n"
        "Model & Meter history (\\%) & With calendar (\\%) & Change (points) & 95\\% CI for change "
        "& Sites improved\\\\\n\\midrule\n"
        + PENDING2
        + rows
        + "\\bottomrule\n\\end{tabular*}\n\\end{table}\n\n"
    )
    head = "\\subsection{Forecast accuracy differed across clinical services}"
    return swap(tex, head, table + head)


def main_part1(tex):
    """Article, ready now: new Fig. 3, Table 2, SARIMA by name, TimeXer with scores pending."""
    tex = figure_and_table(numbering(tex))
    tex = swap(tex, "\nSeasonal autoregression & 14.70", "\nSARIMA & 14.70")
    row = "LightGBM & 11.66 & 13.66 & 12.87 [12.27, 13.72] & 1.51 [1.16, 1.96] & 16.17 & 75.47 "
    row += "& 45.49\\\\\n"
    tex = methods(swap(tex, row, row + PENDING1))
    tex = swap(tex, "We compared ten methods, from", "We compared eleven methods, from")
    tex = swap(
        tex,
        "We fitted one LightGBM model across sites using recent demand and readings from previous "
        "weeks.",
        "We fitted one LightGBM model across sites using recent demand and readings from previous "
        "weeks, and one transformer, TimeXer, using the recent sequence of readings.",
    )
    tex = swap(
        tex,
        "Across the week, LightGBM intervals had a similar mean width but covered 75.47\\% of "
        "readings. The percentage",
        "Across the week, LightGBM intervals had a similar mean width but covered 75.47\\% of "
        "readings (Table~\\ref{tab:benchmark} and Supplementary Data~2). The percentage",
    )
    tex = swap(tex, "for Chronos-3 Large (Fig.~\\ref{fig:benchmark}c,d).", "for Chronos-3 Large.")
    tex = swap(
        tex,
        "from 9.99\\% to 9.79\\% (Fig.~\\ref{fig:benchmark}e).",
        "from 9.99\\% to 9.79\\% (Table~\\ref{tab:calendar}).",
    )
    tex = swap(
        tex,
        "A seasonal autoregression fitted a first-order autoregressive model to differences one "
        "week apart.",
        "A seasonal autoregressive integrated moving average (SARIMA) model described the "
        "difference from the same half-hour a week earlier by a first-order autoregression.",
    )
    tex = swap(
        tex,
        "We supplied Chronos with a weekday bank holiday indicator and LightGBM with the calendar "
        "variables in Fig.~\\ref{fig:benchmark}e.",
        "We supplied the calendar inputs listed in Table~\\ref{tab:calendar}.",
    )
    return swap(
        tex,
        "In Figs.~\\ref{fig:benchmark}e, \\ref{fig:sources}c,d and \\ref{fig:additions}d, the "
        "signed change",
        "In Table~\\ref{tab:calendar} and Figs.~\\ref{fig:sources}c,d and "
        "\\ref{fig:additions}d, the signed change",
    )


def methods(tex):
    """TimeXer in the Methods of the article."""
    tex = swap(
        tex,
        "We expressed the errors relative to mean demand over the week before issue.\n",
        "We expressed the errors relative to mean demand over the week before issue.\n\n"
        "We also fitted a transformer across the 77 sites for each set of inputs. "
        "TimeXer~\\cite{timexer} divides recent demand into patches of 12 hours and relates them "
        "to one another through attention. A summary of the whole history then draws on each "
        "external series. Our version predicted the 103 quantiles of all 336 half-hours together "
        "and minimised the mean quantile loss. We compared "
        f"{len(GRID['runs'])} settings of the look-back, network width, learning rate and dropout "
        "and chose the one with the lowest CRPS in the validation period with meter history "
        "alone. We kept this setting for the other inputs. Each forecast averages the quantiles "
        "of three networks fitted from different random starting points (Method details).\n",
    )
    tex = swap(
        tex,
        "We then added ensemble mean irradiance to each Chronos model and LightGBM.",
        "We then added ensemble mean irradiance to each Chronos model, TimeXer and LightGBM.",
    )
    return tex


def bibliography(bib):
    assert "timexer" not in bib
    return (
        bib.rstrip("\n")
        + """

@inproceedings{timexer,
  author    = {Wang, Yuxuan and Wu, Haixu and Dong, Jiaxiang and Qin, Guo and Zhang, Haoran and Liu, Yong and Qiu, Yunzhong and Wang, Jianmin and Long, Mingsheng},
  title     = {{TimeXer}: Empowering Transformers for Time Series Forecasting with Exogenous Variables},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {37},
  year      = {2024},
  doi       = {10.52202/079017-0015},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2024/hash/0113ef4642264adc2e6924a3cbbdf532-Abstract-Conference.html}
}
"""
    )


def grid_table():
    """Validation CRPS of every setting: look-back and width by learning rate and dropout."""
    runs = pd.DataFrame(GRID["runs"])
    c = runs.pivot_table(
        index=["weeks", "width"], columns=["rate", "dropout"], values="validation_crps_pct"
    )
    assert c.notna().all().all() and c.size == len(runs)
    best = GRID["chosen"]
    lines = []
    for (weeks, width), row in c.iterrows():
        cells = []
        for (rate, dropout), v in row.items():
            hit = dict(weeks=weeks, width=width, rate=rate, dropout=dropout)
            bold = all(best[k] == x for k, x in hit.items())
            cells.append(rf"\textbf{{{v:.2f}}}" if bold else f"{v:.2f}")
        lines.append(f"{weeks} & {width} & " + " & ".join(cells) + "\\\\\n")
    return "".join(lines)


def supplement_part1(tex):
    """Supplement, ready before TimeXer: SARIMA order and references to the dropped panels."""
    tex, s = numbering(tex), GRID["sarima"]
    tex = swap(
        tex,
        "We also fitted a first-order autoregression to weekly differences at each site and "
        "estimated a Gaussian kernel density for each weekday and half-hour.",
        "We also fitted a seasonal autoregressive integrated moving average (SARIMA) model of "
        "order $(1,0,0)(0,1,0)$ with a season of 336 half-hours at each site and estimated a "
        "Gaussian kernel density for each weekday and half-hour.",
    )
    tex = swap(
        tex,
        "\n\\subsection{Scoring and uncertainty for the seven-day forecasts}",
        "\nTo test the choice of SARIMA order, we fitted "
        f"{s['orders']} orders at every site by conditional least squares, with one to five "
        "autoregressive terms and with or without a moving average term and a seasonal moving "
        f"average term. Order ${s['name']}$ had the lowest mean absolute error in the validation "
        f"period. Its mean weekly CRPS in the test was {s['crps']:.2f}\\%, compared with "
        f"{s['published']:.2f}\\% for the simpler model in Table~\\paperref{{tab:benchmark}}.\n"
        "\n\\subsection{Scoring and uncertainty for the seven-day forecasts}",
    )
    tex = swap(
        tex,
        " For reliability (Fig.~\\paperref{fig:benchmark}d), we pooled all 9,584,082 forecasts "
        "per displayed method at each probability.",
        "",
    )
    tex = swap(
        tex,
        "so we assessed calibration over the full test period (Fig.~\\paperref{fig:benchmark}c,d).",
        "so we assessed coverage over the full test period (Table~\\paperref{tab:benchmark}).",
    )
    tex = swap(
        tex,
        "All ten methods in Table~\\paperref{tab:benchmark}",
        "All eleven methods in Table~\\paperref{tab:benchmark}",
    )
    return tex


def after_row(tex, start, end, name, row):
    """Insert `row` below the row of `name` between two markers."""
    i = tex.index(start)
    j = tex.index(end, i)
    lines = tex[i:j].splitlines(keepends=True)
    at = [k for k, line in enumerate(lines) if line.startswith(name + " & ")]
    assert len(at) == 1, (start, name)
    lines.insert(at[0] + 1, row)
    return tex[:i] + "".join(lines) + tex[j:]


def gap(window, service="All"):
    """Chronos-3 Large minus TimeXer: size of the reduction and its interval, as text."""
    d = pd.read_csv(HERE / "data/fitted_differences.csv")
    d = d[d.minus.eq("TimeXer") & d.lead_window.eq(window) & d.service.eq(service)].iloc[0]
    return f"{-d.difference_pp:.2f}", f"{-d.hi95:.2f}", f"{-d.lo95:.2f}", int(d.sites_lower)


def results(tex):
    """The sentences of the article that the TimeXer scores change."""
    b = bench().loc["All"]
    one, week = b.loc["day_1"], b.loc["week"]
    tex = swap(
        tex,
        "compared with 11.66\\% (11.18--12.27\\%) for LightGBM.",
        f"compared with {one.crps_pct:.2f}\\% ({one.crps_lo95:.2f}--{one.crps_hi95:.2f}\\%) for the "
        "transformer TimeXer and 11.66\\% (11.18--12.27\\%) for LightGBM, both fitted to these sites.",
    )
    tex = swap(
        tex,
        "changed mean weekly scores by less than 0.06 percentage points for both models.",
        "changed mean weekly scores by less than 0.06 percentage points for Chronos-3 Large and "
        "LightGBM.",
    )
    d, lo, hi, n = gap("week")
    assert n == 77
    tex = swap(
        tex,
        "Chronos-2 scored 10.96\\% and LightGBM 12.87\\%. The advantage of Chronos-3 Large over "
        "LightGBM averaged 2.88 percentage points (95\\% confidence interval 2.64 to 3.22).",
        "Chronos-2 scored 10.96\\%. Of the two models fitted across these sites, TimeXer scored "
        f"{week.crps_pct:.2f}\\% and LightGBM 12.87\\%. The advantage of Chronos-3 Large averaged {d} "
        f"percentage points over TimeXer (95\\% confidence interval {lo} to {hi}) and 2.88 over "
        "LightGBM (2.64 to 3.22). Chronos-3 Large scored lower than either at all 77 sites.",
    )
    tex = swap(
        tex,
        "compared with 1.32\\% for Chronos-2 and 1.51\\% for LightGBM.",
        f"compared with 1.32\\% for Chronos-2, {week.twcrps95_pct:.2f}\\% for TimeXer and 1.51\\% for "
        "LightGBM.",
    )
    a, i, c = (gap("week", g)[0] for g in ("Acute", "Other inpatient", "Other clinical"))
    tex = swap(
        tex,
        "and 2.62 at other clinical sites (2.31--3.10). The middle half",
        "and 2.62 at other clinical sites (2.31--3.10). Relative to TimeXer they were "
        f"{a}, {i} and {c} percentage points. The middle half",
    )
    assert float(gap("day_1")[0]) > float(gap("day_7")[0])
    tex = swap(
        tex,
        "Both improved on the model fitted across sites. The difference between Chronos-3 Large and "
        "LightGBM narrowed with lead time. Their prediction intervals had similar mean widths, yet "
        "the LightGBM intervals missed more readings.",
        "Both improved on the two models fitted across sites. The advantage of Chronos-3 Large over "
        "TimeXer and LightGBM narrowed with lead time. LightGBM intervals had a similar mean width "
        "to those of Chronos-3 Large, yet missed more readings.",
    )
    return inputs_text(tex)


def inputs_text(tex):
    """What the calendar and the weather added to TimeXer."""
    d = inputs().xs(("All", "week"), level=("service", "lead_window"))
    cal, temp, sun = d.loc["timexer_calendar"], d.loc["timexer_temperature"], d.loc["timexer_solar"]
    assert cal.difference_hi95 < 0 < temp.difference_hi95 and temp.difference_lo95 < 0
    tex = swap(
        tex,
        "LightGBM improved when given the time of day, weekday, month and holiday information.",
        "LightGBM improved when given the time of day, weekday, month and holiday information. "
        f"TimeXer improved from {cal.reference_crps_pct:.2f}\\% to {cal.crps_pct:.2f}\\%.",
    )
    tex = swap(
        tex,
        "For LightGBM, the change in weekly CRPS was 0.01 percentage points (95\\% confidence interval, "
        "$-0.03$ to 0.05).",
        "Neither model fitted across sites did. The change in weekly CRPS was 0.01 percentage points "
        "for LightGBM (95\\% confidence interval, $-0.03$ to 0.05) and "
        f"{temp.difference_pp:.2f} for TimeXer (${temp.difference_lo95:.2f}$ to "
        f"{temp.difference_hi95:.2f}).",
    )
    assert abs(sun.difference_pp + 0.10) < 0.005 and sun.difference_hi95 < 0
    return swap(
        tex,
        "at all 77 sites for Chronos-3 Large and at 34 for LightGBM. The small mean change for LightGBM "
        "alone would have given a misleading impression",
        f"at all 77 sites for Chronos-3 Large, at 34 for LightGBM and at {temp.sites_improved} for "
        "TimeXer. The small mean changes for the two fitted models alone would have given a "
        "misleading impression",
    )


def main_part2(tex):
    """Article, after part 1: the TimeXer scores in Fig. 3, the tables, Fig. 5c,d and the text."""
    tex = numbering_settings(swap(tex, PENDING1, table_row()))
    tex = swap(tex, PENDING2, "")
    tex = after_row(tex, "\\label{tab:calendar}", "\\end{table}", "LightGBM", input_row("calendar"))
    for panel, run in (("c", "temperature"), ("d", "solar")):
        marks = (f"% Scores 5{panel} begin", f"% Scores 5{panel} end")
        tex = after_row(tex, *marks, "LightGBM", input_row(run))
    tex = swap(tex, caption("fig3_part1"), caption("fig3"))
    tex = swap(
        tex,
        "We returned to the ten forecasts from meter readings alone",
        "We returned to the eleven forecasts from meter readings alone",
    )
    n = json.loads((HERE / "data/lowest.json").read_text())["methods_lowest_anywhere"]
    words = {3: "three", 4: "four", 5: "five"}
    tex = swap(tex, "Only three of the ten methods", f"Only {words[n]} of the eleven methods")
    return results(tex)


def effect(name):
    """Rise in holiday CRPS when the bank holiday indicator is switched off."""
    f = json.loads((HERE / "data/holiday_flag.json").read_text())[name]
    return f["crps_flag_off"] - f["crps_flag_on"]


def supplement_part2(tex):
    """TimeXer in the supplement, after part 1."""
    tex, g = numbering_settings(tex), GRID["chosen"]
    assert max(effect("temperature"), effect("solar")) < 0.1
    three = [r["crps"] for r in GRID["networks"]]
    tex = swap(
        tex,
        "\n\\subsection{Scoring and uncertainty for the seven-day forecasts}",
        "\n"
        "We fitted the transformer TimeXer\\textsuperscript{\\ref{slit:timexer}} across the same "
        "sites. The network splits the look-back into patches of 24 half-hours and adds one "
        "learned token that summarises the whole history. Each block applies attention among "
        "these tokens and then lets the summary token attend to one token for every external "
        "series. We followed the published implementation, with two blocks and eight attention "
        "heads, and made two changes. The external series covered the seven days after issue as "
        "well as the look-back, because the calendar and the weather forecast were known at "
        "issue. The output layer returned 103 quantiles for each of the 336 half-hours through a "
        "shared map with 16 components. We standardised demand over the look-back and minimised "
        "the quantile loss averaged over all levels and leads, after dividing demand by each "
        "site's mean during estimation.\n\n"
        "Each training step used 512 combinations of site and issue time, drawn from every "
        "half-hour of the estimation period that met the eligibility rule. No target fell after "
        "30 January 2025. We used the Adam optimiser. After every 250 steps we computed CRPS for "
        "the daily 16:30 issues in the validation period and stopped once ten successive checks "
        "brought no improvement. We varied the look-back, network width, learning rate and "
        "dropout (Supplementary Table~\\ref{tab:transformer}). The chosen setting used "
        f"{g['weeks']} weeks of history, a width of {g['width']}, a learning rate of "
        f"${rate_text(g['rate'])}$ and dropout of {g['dropout']:g}. We applied it to every set of "
        "inputs. Reported forecasts average the quantiles of three networks with different random "
        f"seeds. With meter history alone, their separate weekly CRPS ranged from "
        f"{min(three):.2f}\\% to {max(three):.2f}\\% in the test. The calendar inputs were the "
        "bank holiday indicator and sine and cosine terms for the time of day, day of the week "
        "and time of year. The validation period contained no bank holiday, so neither the setting nor "
        "the stopping point reflects accuracy on those dates. Once we added temperature, TimeXer no "
        "longer responded to the bank holiday indicator. Setting the indicator to zero raised CRPS in "
        f"the first 24 hours on the 11 test holidays by {effect('calendar'):.1f} percentage points for the "
        f"model with calendar inputs and by less than 0.1 points once temperature was included.\n"
        "\n\\subsection{Scoring and uncertainty for the seven-day forecasts}",
    )
    columns = " & ".join(
        f"\\shortstack{{Rate ${rate_text(r)}$\\\\dropout {d:g}}}"
        for r, d in sorted({(x["rate"], x["dropout"]) for x in GRID["runs"]})
    )
    head = "\\subsection{Quantile resolution in calendar-day peak forecasts}"
    tex = swap(
        tex,
        head,
        "\\subsection{Settings of the transformer}\n\n"
        "\\begin{table}[!ht]\n" + caption("table_transformer") + "\\label{tab:transformer}\n"
        "\\centering\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
        "\\renewcommand{\\arraystretch}{1.08}\n"
        "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}rrrrrr@{}}\n\\toprule\n"
        "\\shortstack{Look-back\\\\(weeks)} & Width & "
        + columns
        + "\\\\\n\\midrule\n"
        + grid_table()
        + "\\bottomrule\n\\end{tabular*}\n\\end{table}\n\n"
        + head,
    )
    last = tex.rindex("\\end{enumerate}")
    item = (
        "\\item\\label{slit:timexer}Wang, Y. et al. "
        "\\href{https://doi.org/10.52202/079017-0015}{TimeXer: empowering transformers for time "
        "series forecasting with exogenous variables}. "
        "\\emph{Adv. Neural Inf. Process. Syst.} \\textbf{37} (2024).\n"
    )
    return tex[:last] + item + tex[last:]


def rate_text(rate):
    power = f"{rate:.0e}"
    return f"{power[0]}\\times10^{{{int(power[2:])}}}"


def apply(folder, part):
    """Edit the documents in `folder` and copy the panels. Nothing is written if one edit fails."""
    names = ["main.tex", "supplements.tex", "references.bib"]
    text = {n: (folder / n).read_text() for n in names}
    if part == 1:
        text["main.tex"] = main_part1(text["main.tex"])
        text["supplements.tex"] = supplement_part1(text["supplements.tex"])
        text["references.bib"] = bibliography(text["references.bib"])
    else:
        text["main.tex"] = main_part2(text["main.tex"])
        text["supplements.tex"] = supplement_part2(text["supplements.tex"])
    for n in names:
        (folder / n).write_text(text[n])
    for n in ["benchmark_crps", "benchmark_mae", "benchmark_placeholder"]:
        shutil.copyfile(HERE / f"out/{n}.pdf", folder / f"figures/{n}.pdf")
    print(f"Applied part {part} to {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, choices=[1, 2], required=True)
    parser.add_argument("--folder", type=Path, required=True, help="the article folder to edit")
    args = parser.parse_args()
    apply(args.folder, args.part)
