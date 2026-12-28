"""Reordered DRAFT of the article (user, 22 December 2026): past data, then forecasts, then scenarios.

    python3 apply_restructure.py        writes draft/ from the live article; never touches revision/

Text moves unchanged unless an entry below says otherwise. Numbers are the same as in the live article.
"""

import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE = HERE.parents[2] / "revision"
DRAFT = HERE / "draft"


def swap(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:90])
    return s.replace(a, b)


def paragraphs(block, start):
    """The paragraph of `block` that begins with `start`, and the block without it."""
    parts = block.split("\n\n")
    hit = [p for p in parts if p.startswith(start)]
    assert len(hit) == 1, (len(hit), start)
    return hit[0], "\n\n".join(p for p in parts if p is not hit[0])


OPENING = r"""The previous sections describe demand in the past. A forecast is a more difficult test of the same information, because it must predict days that the model has not seen. It can also use only the information that is available at the time of issue (e.g., a temperature forecast). If a source of information decreases the forecast error, it contains something about future demand that past meter readings do not show. Further, a forecast can answer a question that past observations cannot answer, because we can change its weather input and examine how demand would change. Before a model can be used for this purpose, we must determine how accurate it is. We therefore started with meter readings alone, and then added the calendar, weather forecasts and visits one after the other.

"""
NEIGHBOURS = r"""Hospitals that are near each other have almost the same weather, so their demand could also change in the same way. If this were true, a trust could estimate the demand of a site without a meter from the readings of a nearby site. To verify this, we compared daily grid demand between pairs of sites. The mean correlation was 0.17 for sites less than 50\,km apart and 0.18 for sites at least 200\,km apart, although their realised temperatures were almost identical at short distances (0.995). A trust therefore cannot replace the meter readings of one site with those of a nearby site. Together, these comparisons show that the clinical services, the size and the generators of a site explain most of the differences between sites. Of the external conditions that we examined, the calendar and the temperature had the strongest relations with grid demand. However, a comparison of past days does not show if a trust can use this information in advance."""
LOCATION = r"""The location of a site could also change how predictable its demand is. To examine this, we compared the CRPS of Chronos-3 Large in the northern and in the southern group of sites (Fig.~\ref{fig:geography}a). The weekly CRPS was 1.05 percentage points higher in the north than in the south (95\% CI, $-0.96$ to 4.72). The northern group contains more acute hospitals, which had larger errors. With the same proportions of the clinical groups, the difference disappeared ($-0.01$; $-1.68$ to 1.76). Forecast error is therefore related to the type of site and not to its latitude. Our findings suggest that national plans can use the same forecast framework in all regions, but that each site needs its own meter readings."""
OTHER = r"""\subsection{Contribution of visits and other information to forecast accuracy}

On past days, visits contained little information about grid demand beyond the calendar and the size of a site. To determine if they can still improve a forecast, we added the visits of earlier days to the forecasts for 31 sites in November and December 2024. The models already had the calendar and the temperature forecast. The mean weekly CRPS changed by less than 0.1 percentage points ($-0.03$ for LightGBM and $+0.06$ for Chronos-3 Large). Only 16 and 12 of the 31 sites, respectively, had more accurate forecasts. This result agrees with our comparison of past days. The two quantities have the same weekly pattern, and a model already learns this pattern from the meter readings.

"""


def main():
    s = (LIVE / "main.tex").read_text()
    head, rest = s.split("\\section{Results}\n", 1)
    results, tail = rest.split("\\medskip\n\\section{Discussion}", 1)
    blocks = re.split(r"(?=\\subsection\{)", results)
    sec = {re.match(r"\\subsection\{([^}]*)", b).group(1): b for b in blocks[1:]}
    names = dict(
        daily="Daily, weekly and seasonal patterns of grid demand",
        size="Grid demand and the size of sites",
        readings="Forecasts of grid demand from meter readings",
        calendar="Contribution of the calendar to forecast accuracy",
        errors="Differences in forecast error between sites",
        weather="Realised weather and grid demand",
        temperature="Contribution of temperature forecasts to forecast accuracy",
        visits="Visits and grid demand",
        england="Electricity use and forecast error across England",
    )
    b = {k: sec.pop(v) for k, v in names.items()}
    scenarios = "".join(sec.values())
    assert len(sec) == 3

    # Past data
    b["weather"] = swap(b["weather"], "which we examine in the next section.", "which we examine in later sections.")
    b["weather"] = swap(
        b["weather"],
        "For this reason, we added the temperature forecast to our framework before all other weather forecasts.",
        "For this reason, temperature is the first weather variable that we add to the forecasts in the later sections.",
    )
    moved, b["visits"] = paragraphs(b["visits"], "These results suggest that visits can add little")
    _, b["england"] = paragraphs(b["england"], "To check if forecasts are equally accurate")
    e = b["england"]
    e = swap(e, "\\subsection{Electricity use and forecast error across England}", "\\subsection{Electricity use and grid demand across England}")
    e = swap(e, "\\textbf{Electricity use, grid demand and forecast error across England.}", "\\textbf{Electricity use and grid demand across England.}")
    e = swap(e, "which is important for \\textbf{e} and \\textbf{f}.", "which is important for \\textbf{e}.")
    e = swap(e, "\\panel{e}{places_power}\\hfill\\panel{f}{places_crps}", "\\panel{e}{places_power}")
    e = re.sub(r"\\newline\\textbf\{f\}, Forecast error[^\n]*\n", "", e, count=1)
    e = swap(e, "Bars in \\textbf{b,e,f} and", "Bars in \\textbf{b,e} and")
    assert e.rstrip().endswith("\\clearpage\n% Placeholder subsections for the scenario analysis. No findings are reported here.")
    e, marker = e.rstrip().split("\\clearpage\n%")
    b["england"] = e.rstrip() + "\n\n" + NEIGHBOURS + "\n\n"
    scenarios = "\\clearpage\n%" + marker + "\n" + scenarios

    # Forecasts: meter readings alone, then each further input
    title = "\\subsection{Forecasts of grid demand from meter readings}\n\n"
    b["readings"] = swap(b["readings"], title, title + OPENING)
    b["readings"] = swap(
        b["readings"],
        "To determine how accurately grid demand can be predicted, we first used only the past meter readings of each site.",
        "In the first forecasts, our framework used only the past meter readings of each site.",
    )
    b["readings"] = swap(b["readings"], "Each day at 16:30, our framework gave", "Each day at 16:30, it gave")
    d = b["errors"]
    upper = "The upper limit of a forecast is important if a trust"
    d = swap(d, upper, LOCATION + "\n\n" + upper)
    d = swap(
        d,
        "In the next two sections, we therefore examine how weather changes grid demand and if a temperature forecast can supply this information.",
        "In the next two sections, we therefore add the calendar and then a temperature forecast to the model.",
    )
    b["errors"] = d
    t = b["temperature"]
    t = swap(
        t,
        "The realised temperature is not known when a demand forecast is issued.",
        "On past days, temperature had the strongest relation with grid demand of the four weather variables (Fig.~\\ref{fig:realised}). However, the realised temperature is not known when a demand forecast is issued.",
    )
    t = swap(t, "This agrees with the previous section, in which realised irradiance", "This agrees with our comparison of past days, in which realised irradiance")
    b["temperature"] = t
    care = moved[moved.index("We also tested other information about the need for care."):]
    care = swap(
        care,
        "We also tested other information about the need for care. Forecasts of air pollution",
        "Other data could describe the need for care better than the number of visits. We therefore also tested forecasts of air pollution",
    )
    care = swap(
        care,
        "and quarterly data on hospital beds also changed the CRPS of LightGBM by less than 0.1 percentage points.",
        "and quarterly data on hospital beds. These data also changed the CRPS of LightGBM by less than 0.1 percentage points.",
    )
    b["other"] = OTHER + care + "\n\n"

    order = ["daily", "size", "weather", "visits", "england", "readings", "errors", "calendar", "temperature", "other"]
    body = blocks[0] + "".join(b[k].rstrip() + "\n\n" for k in order) + scenarios
    out = head + "\\section{Results}\n" + body + "\\medskip\n\\section{Discussion}" + tail

    # A figure shorter than a page would otherwise hold back all later figures
    out = re.sub(r"\\renewcommand\*?\{?\\floatpagefraction\}?\{[\d.]+\}\n?", "", out)
    out = swap(out, "\\begin{document}\n", "\\renewcommand{\\floatpagefraction}{0.4}\n\\begin{document}\n")

    # Introduction and Discussion in the same order
    out = swap(
        out,
        "In the first step, we determine how grid demand changes between clinical groups, seasons, weather conditions, daily numbers of visits and locations. For the comparison between locations, we add annual data from 1,736 NHS sites. In the second step,",
        "In the first step, we examine only past observations. We determine how grid demand changed between clinical groups, seasons, weather conditions, daily numbers of visits and locations. For the comparison between locations, we add annual data from 1,736 NHS sites. In the second step,",
    )
    out = swap(
        out,
        "A decrease in forecast error therefore shows the value of the added information.",
        "A decrease in forecast error therefore shows the value of the added information. \\textit{[Third step to be added.]}",
    )
    first = out.index("First, each site has a stable weekly pattern with a high base load")
    last = "The latitude of a site and its number of visits explained little."
    end = out.index(last) + len(last)
    out = out[:first] + (
        "First, each site has a stable weekly pattern with a high base load. The clinical services, the size and the generators of a site explained most of the differences between sites, and the latitude and the number of visits explained little. "
        "Second, temperature had the strongest relation with grid demand of all external conditions that we tested. Grid demand was higher on cold days in all three clinical groups and higher on hot days mainly at acute hospitals. "
        "Third, a forecast can use this information in advance. A pretrained model predicted grid demand without training on NHS data, and a local temperature forecast made the demand forecast more accurate at each of the 77 sites."
    ) + out[end:]

    # Figure numbers used by the supplement
    figs = re.findall(r"\\label\{(fig:[a-z]+)\}", out)
    assert len(figs) == 8, figs
    sup = (LIVE / "supplements.tex").read_text()
    texts = {}
    for name, text in (("main.tex", out), ("supplements.tex", sup)):
        for i, f in enumerate(figs, 1):
            text, n = re.subn(rf"(\\DisplayNumber\{{{f}\}}\{{)\d+(\}})", rf"\g<1>{i}\2", text)
            assert n == 1, (name, f)
        texts[name] = text
    (DRAFT / "figures").mkdir(parents=True, exist_ok=True)
    for f in LIVE.iterdir():
        if f.suffix in {".bib", ".bst", ".py"} and f.name != "export_figures.py":
            shutil.copyfile(f, DRAFT / f.name)
    for f in (LIVE / "figures").glob("*.pdf"):
        shutil.copyfile(f, DRAFT / "figures" / f.name)
    for f in (HERE / "out").glob("*.pdf"):
        shutil.copyfile(f, DRAFT / "figures" / f.name)
    for name, text in texts.items():
        (DRAFT / name).write_text(text)
    print("draft written, figures now:", ", ".join(f"{i} {f[4:]}" for i, f in enumerate(figs, 1)))


if __name__ == "__main__":
    main()
