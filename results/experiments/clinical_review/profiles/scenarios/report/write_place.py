"""Writes part_place.tex; the counts come from place_agreement.csv."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
t = pd.read_csv(HERE.parent / "place_agreement.csv")
p = t[t.contrast.isin(["north", "london", "rural"])]
words = "zero one two three four five six seven eight nine ten".split()
n = int(p.consistent.sum())
print(p[p.consistent].to_string())


def v(sc, contrast, col):
    season = {"s": "summer", "w": "winter"}[sc[0]]
    return f"\\val{{place_agreement|scenario=='{sc}' and season=='{season}' and days=='extreme' and contrast=='{contrast}'|{col}|.1f}}"


text = rf"""\section{{North and south, London, towns and countryside}}

If the reaction to extreme weather depended on place, the NHS could plan by region. We therefore compared sites in northern and southern England, in London and elsewhere, and in rural and urban areas, with the clinical group and combined heat and power held fixed. The Midlands belong to neither north nor south. We found no difference between places that repeats from one event to the next. We tested three contrasts in four events and in a climate that is 4\,$^\circ$C warmer, which gave {len(p)} comparisons. In only {words[n]} of them did all models agree on the direction and most of them exclude zero. Two of these concern London and are small, and two concern northern England in the cold of early spring 2018.

The readings also show the difference in northern England, but they do not show an effect of the region. In early spring 2018, all six models gave a smaller increase in the north than in the south, and the readings agree: demand rose by \val{{north_cold|quantity=='measured rise per deg C colder'|north|.1f}}\% for each degree of cold at northern sites and by \val{{north_cold|quantity=='measured rise per deg C colder'|south|.1f}}\% at southern sites. However, our 10 northern sites belong to only two trusts. Both trusts lie within the range of the nine southern trusts, and a random choice of two trusts gives such a difference in 19\% of cases. The result can therefore describe these two trusts, for example how they heat their buildings, and not the north of England.

An apparent difference in London comes from the models. On the coldest days of 2010 to 2011, the regression and the three Chronos models give a smaller increase in London than elsewhere, by 8 to 16 percentage points (Fig.~\ref{{fig:place}}). However, the cold was as strong in London, and measured demand there does not react less: the four sites rank between 47 and 73 on a scale from 0 (weakest reaction to cold) to 100. The difference therefore comes from the models and not from the hospitals. Only four of the 77 sites are in London and only eight are rural, so our sample cannot exclude moderate differences. The type of hospital is a better guide in heat: all models give a larger increase at acute hospitals than at other sites on the hottest days of 2026, by {v("s2026","acute","smallest")} to {v("s2026","acute","largest")} points, although most of the intervals include zero.

\begin{{figure}}[t]
\single{{night_places}}
\caption{{\textbf{{Differences between places and types of hospital.}} The first two panels show how much more demand changes in the first group than in the second on the hottest and coldest days. The third panel shows the same comparison for the change in CRPS when the forecasts of all levels are combined (Fig.~\ref{{fig:levels}}a). Values near zero mean that both groups react alike. The contrasts of place compare sites of the same clinical group and with the same use of combined heat and power (CHP). Lines show 95\% confidence intervals from trusts. The linear regression is not shown because its intervals are several times wider.}}
\label{{fig:place}}
\end{{figure}}
"""
(HERE / "part_place.tex").write_text(text)
