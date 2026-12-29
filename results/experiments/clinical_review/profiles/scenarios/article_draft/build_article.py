"""Builds article_draft.pdf: a copy of the live article with the new title, abstract, framing, three new parts of the results and two figures.

    python build_article.py        writes main.tex, references.bib and article_draft.pdf in this folder; ../../revision is only read
Every edit must match the live text exactly once. If the live article changes at one of these places, the script stops and names the place.
"""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE = HERE.parents[1] / "revision"
OUT = HERE.parent / "figures/out"
TITLE = "Forecasting hospital electricity demand reveals heterogeneity in climate resilience"

ABSTRACT = r"""The National Health Service (NHS) is the largest public sector user of energy in the United Kingdom, and its hospitals must continue to operate in extreme heat and cold. However, little is known about how the electricity demand of different hospitals reacts to such weather. Here we combine 4.4 million half-hourly electricity readings from 77 NHS sites in England with weather, visits and national data on NHS buildings. Local temperature forecasts made the predictions of the most accurate forecast model better at all 77 sites. We then gave the forecast models the weather of an extreme summer and an extreme winter. At only 25\% of the sites, demand increased by less than 5\% in both cases. The reaction to heat was not related to the reaction to cold, and the type and location of a site explained little of the differences. Across 2,573 NHS sites, hot days, old buildings with severe defects and vulnerable people rarely occurred together. Climate resilience therefore has several parts, and each hospital needs its own assessment."""

EDITS = [
    ("\\newcommand{\\PaperTitle}{Probabilistic forecasting of hospital electricity demand across England}", f"\\newcommand{{\\PaperTitle}}{{{TITLE}}}"),
    # Introduction: weather and resilience in place of low-carbon heating.
    (" The NHS in England aims to reach net zero by 2040 for the emissions that it controls directly~\\cite{nhsnetzero}, and the heating of buildings is a primary source of these emissions~\\cite{nhsfiveyears}. To reach this target, hospitals must replace gas boilers with low-carbon heating (e.g., heat pumps). A heat pump needs most electricity on cold days. This additional demand must share one electrical supply with operating theatres, diagnostic equipment and ventilation systems. Before a trust installs low-carbon heating, it must therefore know how much electricity each site already uses, at which hours it uses this electricity, and why the demand changes.",
     " Electricity is necessary for a large part of patient care, because it supplies operating theatres, diagnostic equipment, ventilation and cooling. The demand of a hospital is not constant. It changes with the hour, the day of the week and the season, and it also changes with the weather (e.g., on a hot afternoon with much cooling). A hospital can prepare for extreme weather only if it knows how much electricity it uses, at which hours it uses this electricity, and how its demand reacts to heat and cold."),
    ("The capacity of the electrical supply can limit these plans. Kettering General Hospital, for example, reported that its electrical system was at its capacity limit, and its plan for a new energy centre included high-voltage cables, transformers and a substation~\\cite{kettering2025}.",
     "The electrical supply of a hospital has a fixed capacity, and some hospitals have little unused capacity. Kettering General Hospital, for example, reported that its electrical system was at its capacity limit~\\cite{kettering2025}."),
    ("Extreme weather can increase electricity demand and the need for care at the same time.", "Extreme weather can increase electricity demand and the need for care at the same time. For this reason, the climate resilience of hospitals is important. The IPCC defines resilience as the capacity of a system to cope with a hazardous event and to keep its essential function~\\cite{ipccglossary}."),
    ("In all European scenarios that the Intergovernmental Panel on Climate Change examined,", "In all European scenarios that the IPCC examined,"),
    ("To select the hours in which a heat pump fills a hot water store, for example, a trust must know the expected demand and the range of possible demand on the next day. A probabilistic forecast gives this range.",
     "To prepare for a hot afternoon, for example, a trust must know the expected demand and the range of possible demand on the next day. A probabilistic forecast gives this range. A forecast model can also show how a site would react to weather that it has not yet had, if the model receives the weather of a past extreme season."),
    ("In each comparison, all forecasts use the same sites, times and observations. A decrease in forecast error therefore shows the value of the added information.",
     "In each comparison, all forecasts use the same sites, times and observations. A decrease in forecast error therefore shows the value of the added information. In the third step, we give the forecast models the weather of an extreme summer and an extreme winter to measure how resilient the demand of each site is. We then compare these results with the condition of the buildings and with the heat and the population around 2,573 NHS sites. We find that the reactions to heat and to cold, the condition of the buildings and the vulnerability of the population are separate parts of climate resilience, which rarely occur together."),
    # Results: the same facts, with weather and supply in place of new equipment.
    ("To plan new electrical equipment, a trust must know how much of the demand continues at night, when most scheduled care stops.", "To understand the electricity demand of a hospital, it is important to know how much of the demand continues at night, when most scheduled care stops."),
    ("The season and the hour of the highest demand are important for low-carbon heating, because a heat pump adds demand in cold weather.", "The season and the hour of the highest demand are important for the electrical supply, because extreme weather adds demand at specific hours and in specific months."),
    ("A heating system that operates mainly on winter mornings would therefore add its load at the hours and in the months in which grid demand is already high. If a trust can store heat (e.g., in hot water tanks), it could operate the heat pump at night, when grid demand is lower.",
     "Additional demand on a cold winter morning would therefore occur at the hours and in the months in which grid demand is already high. By contrast, additional demand on a hot afternoon would occur in the season in which most sites have lower demand."),
    ("This result is important for net zero plans. If a hospital removes its CHP units to decrease its emissions, the grid must supply this electricity in addition to the demand of the new heating system. The present grid demand of such a hospital is therefore not a sufficient basis to calculate the unused capacity of its electrical supply. The CHP units are also relevant for forecasts, because a change in their output changes grid demand even if the hospital uses the same amount of electricity.",
     "The grid demand of such a hospital is therefore only a part of the electricity that it uses. The CHP units are also relevant for forecasts, because a change in their output changes grid demand even if the hospital uses the same amount of electricity."),
    ("It is also important for long-term plans, because climate change makes hot days more frequent~\\cite{ipccar6europe} and heat pumps add demand on cold days.", "It is also important in the long term, because climate change makes hot days more frequent~\\cite{ipccar6europe}."),
    ("This result is important for the plans of the NHS, because grid demand already increases in cold weather before heat pumps replace gas boilers. The load of the heat pumps would be added to this increase.", "This result was not obvious, because most NHS sites use gas for heating. It suggests that electrical equipment (e.g., fans, pumps and electric heaters) also has a higher load in cold weather."),
    ("A trust can move a flexible load (e.g., a heat pump) only if it also knows the time of the peak.", "To prepare for a peak, a trust must also know the time at which it will occur."),
    ("A temperature forecast can help a hospital to select the hours in which it should not operate flexible loads.", "A temperature forecast can thus help a hospital to identify the hours in which its electrical supply has least unused capacity."),
    ("National plans for the NHS need to know if results from one part of England apply to other parts.", "It is important to know if results from one part of England apply to other parts."),
    ("Our findings suggest that national plans can use the same forecast framework in all regions, but that each site needs its own meter readings.", "Our findings suggest that the same forecast framework is suitable for all regions, but that each site needs its own meter readings."),
    # Upper limits: on average correct with the temperature forecast, but too low on the hottest days; no advice on reserves.
    ("The peak usually occurs in the morning, so new equipment that operates in the morning would increase it.", "The peak usually occurs in the morning."),
    (" A trust that uses this limit would reserve more capacity than necessary.", ""),
    ("Such a limit seldom fails, but it can cause a trust to reserve more capacity than it needs. One reason", "One reason"),
    ("With a temperature forecast, a trust can use a lower limit for the next week, and the risk that demand exceeds it is still close to 1\\%.",
     "With a temperature forecast, the limit for the next week is lower, and the mean risk that demand exceeds it is still close to 1\\%. On the hottest days, however, this risk is higher, as we show below."),
    # Discussion.
    ("Third, the clinical services, the size and the generators of a site explained most of the differences between sites.", "Third, the clinical services, the size and the generators of a site explained most of the differences in the level of demand between sites."),
    ("Annual totals do not show if the electrical supply of a hospital has capacity for new equipment. In this study, we used half-hourly meter readings and a forecast framework to examine when and why grid demand changes at 77 NHS sites. We find three main results.",
     "Annual totals do not show how a hospital reacts to extreme weather. In this study, we used half-hourly meter readings and a forecast framework to examine when and why grid demand changes at 77 NHS sites. We find four main results."),
    ("The latitude of a site and its number of visits explained little.\n", "The latitude of a site and its number of visits explained little. Fourth, sites were very different in their resilience to extreme weather. At only one in four sites, demand increased by less than 5\\% in extreme heat and also in extreme cold, and descriptions of the sites did not predict which sites these were.\n"),
]
HEATING = re.compile(r"These results have consequences for low-carbon heating\..*?\n")
RESILIENCE = r"""These results suggest that climate resilience is not one property of a hospital. The reaction of demand to heat was not related to the reaction to cold, and we found no clear relation between these reactions and the condition of the buildings. Across England, hot days and vulnerable people rarely occurred together. This is important for any national assessment that uses only descriptions of a site (e.g., its type, age and location). In our data, such descriptions did not predict how the demand of a site reacts to extreme weather, but its own meter readings did. A stable demand also has a limited meaning. It shows that the electrical supply has no large additional load in extreme weather, but it does not show that patients are comfortable. A building without cooling equipment can have a stable demand and high indoor temperatures at the same time. The resilience of electricity demand is thus one part of climate resilience, and an assessment must also include the building and the people who use it. Hot days will become more frequent~\cite{ipccar6europe,ukcp2022}, so the differences that we found in heat will become more important.
"""
LIMIT = r"""The fifth limitation concerns the results for extreme weather. We compared forecasts, and not measured demand, because the most extreme seasons are outside our meter records. Almost all of the hottest and coldest days in these seasons were also outside the temperatures of the training data, and the forecasts underestimated the reaction to heat in 2025. The share of resilient sites could therefore be lower than 25\%, as the meter readings suggest (16\%). All six models gave an increase in heat and in cold, but its size depended on the model. For the average site, it was between 2.0\% (TimeXer) and 7.4\% (Chronos-3 Large) in heat, and between 3.0\% (LightGBM) and 18.6\% (linear regression) in cold. The severe backlog comes from reports by the trusts, and about half of the sites reported no severe backlog. Finally, people do not always use the nearest hospital, and we had no data on clinical services during extreme weather. We therefore cannot show if hospitals with a resilient demand also gave better care.

Future studies can address these limitations."""
END = ("With its meter readings, the calendar and a local temperature forecast, a trust can estimate the grid demand of each site for the next week, and it can identify the days and the hours in which the electrical supply has least unused capacity.",
       "With its meter readings, the calendar and a local temperature forecast, a trust can estimate the grid demand of each site for the next week. With the weather of a past extreme season, it can also estimate how each site would react to heat and to cold before such a season occurs.")  # fmt: skip
MORE = [
    END,
    ("Our results already give trusts a practical basis for their plans.", "Our results already have a practical use."),
    ("Future studies can address these limitations.", LIMIT),
    ("(Figs.~\\ref{fig:data},~\\ref{fig:realised} and~\\ref{fig:geography}).", "(Figs.~\\ref{fig:data},~\\ref{fig:realised} and~\\ref{fig:geography})."),
    ("As a check, we also did a separate next-day test with different dates for estimation, validation and the test.", "As a check, we also did a separate next-day test with different dates for estimation, validation and the test. In the last step, we gave the models the weather of extreme seasons (Fig.~\\ref{fig:extremes}) and compared the results with the condition of the buildings and the population near NHS sites (Fig.~\\ref{fig:vulnerability})."),
    ("We used ONS postcode centroids from", "We used the 2021 Census~\\cite{census2021}, the Indices of Deprivation 2025~\\cite{iod2025} and ONS postcode centroids from"),
    ("reanalyses for realised weather. Other sources", "reanalyses for realised weather, NEX-GDDP-CMIP6 for the earlier and the present climate~\\cite{nexgddp} and forecasts of the Met Office model from Open-Meteo for the heat of cities~\\cite{openmeteo}. Other sources"),
    ("under the Open Government Licence v3.0 and OS data", "under the Open Government Licence v3.0, Met Office data from Open-Meteo (CC BY 4.0), NEX-GDDP-CMIP6 data of NASA (CC BY-SA 4.0) and OS data"),
    ("\\subsection{Forecast accuracy and uncertainty}\n", None),
]


def once(text, old, new):
    assert text.count(old) == 1, f"{text.count(old)} matches: {old[:90]}"
    return text.replace(old, new)


def article():
    t = (LIVE / "main.tex").read_text()
    for old, new in EDITS:
        t = once(t, old, new)
    a, b = t.index("\\noindent The National Health Service (NHS) is the largest public sector user of energy in the United Kingdom. In England"), t.index("\\textit{[Part 3 to be added.]}")
    t = t[:a] + "\\noindent " + ABSTRACT + t[b + len("\\textit{[Part 3 to be added.]}") :]
    a, b = t.index("% Placeholder subsections"), t.index("\\medskip\n\\section{Discussion}")
    t = t[:a] + (HERE / "sections.tex").read_text() + "\\clearpage\n" + t[b:]
    assert len(HEATING.findall(t)) == 1
    t = HEATING.sub(lambda _: RESILIENCE, t)
    for old, new in MORE:
        t = once(t, old, (HERE / "methods.tex").read_text() + old if new is None else new)
    return t


def main():
    text = article()
    (HERE / "main.tex").write_text(text)
    (HERE / "references.bib").write_text((LIVE / "references.bib").read_text() + (HERE / "references_more.bib").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copytree(LIVE / "figures", work / "figures")
        for f in OUT.glob("art_*.pdf"):
            shutil.copy(f, work / "figures")
        for f in (HERE / "main.tex", HERE / "references.bib", LIVE / "naturemagnourl.bst"):
            shutil.copy(f, work)
        tex = ["pdflatex", "-interaction=nonstopmode", "main.tex"]
        for command in (tex, ["bibtex", "main"], tex, tex, tex):
            r = subprocess.run(command, cwd=work, capture_output=True, text=True, errors="replace")
            if command[0] == "bibtex":
                print("bibtex:", [v for v in r.stdout.splitlines() if "arning" in v or "rror" in v] or "clean")
        log = [v for v in r.stdout.splitlines() if re.match(r"!|Overfull|LaTeX Warning|Package .* Warning", v) or "Float too large" in v]
        print("\n".join(log[:20]) or "no warnings")
        print(next((v for v in r.stdout.splitlines() if "Output written" in v), "no output"))
        shutil.copy(work / "main.pdf", HERE / "article_draft.pdf")
    print("words in the abstract", len(re.sub(r"[\\{}]", "", ABSTRACT).split()), "| in the title", len(TITLE.split()))
    for name in ("extremes", "vulnerability"):
        c = text[: text.index("\\label{fig:" + name)].rpartition("\\caption{")[2]
        c = re.sub(r"\\textbf\{([^}]*)\}", r"\1", c.replace("\\newline", " ").replace("\\,", "").replace("$^\\circ$", ""))
        print("caption", name, len(c.split()), "words")


if __name__ == "__main__":
    main()
