"""Table 1: the benchmark ladder, as a LaTeX tabular for ``\\input{table1}`` (writes ../table1.tex).

Rows: every model of ``_fig2.MODELS`` in the fixed order (reference rules, statistical models,
trained models, pretrained models; never sorted by score). Columns: site-scaled WIS (%) at leads of
1, 2, 7 and 14 days (every eligible test case at that lead), then at a one-day lead: CRPS (%,
site-scaled like WIS, 13 levels), coverage of the central 80% interval (0.10 to 0.90 quantiles; %
of scored half-hours, pooled) and its mean width (kWh per half-hour, pooled over half-hours, so
large sites weigh more). A cell whose forecast file does not exist yet holds "--", never 0.

Final block: Chronos-3 Large (32,768 half-hours, no covariates) minus each of two comparators, in
WIS points at each lead (negative = Chronos-3 Large better), equal-site mean on identical
half-hours, with the 95% interval of the scorer's paired 14-day block bootstrap (3,999 draws) on
the line below as (lower, upper). Comparators, by a fixed rule: the trained model and the statistical model with
the lowest one-day WIS among those that exist (one of each role, so the block does not compare two
variants of one model); the choice is printed and written to fig2_numbers.json.

Formats (figure specification): percentages and points to 1 decimal, coverage as an integer %, width
to 3 significant digits. Source: ``fig2_scores/summary.csv`` and ``pairs.csv``.
"""

import _fig2 as F
import _paper as P
import numpy as np

DASH = "--"
CONTRAST_ROLES = ("trained", "statistical")
OUT = P.PAPER / "table1.tex"


def num(v, fmt="{:.1f}"):
    if v is None or not np.isfinite(v):
        return DASH
    text = fmt.format(v)  # text-mode minus keeps the body font's digits
    return text.replace("-", r"\textminus{}") if text.startswith("-") else text


def sig3(v):
    if v is None or not np.isfinite(v):
        return DASH
    return f"{v:.{max(0, 2 - int(np.floor(np.log10(abs(v)))))}f}" if v else "0"


def comparators(wis1):
    """Strongest model of each contrast role at lead 1 (lowest one-day WIS among those that exist)."""
    out = []
    for r in CONTRAST_ROLES:
        keys = [k for k in F.MODEL_ORDER if F.role(k) == r and np.isfinite(wis1.get(k, np.nan))]
        if keys:
            out.append(min(keys, key=lambda k: wis1[k]))
    return out


def main():
    F.check_fresh()
    s = F.summary()
    pairs = F.pairs()
    wis = F.score_grid("wis")
    lead1 = s[s.lead.eq(1)].set_index("model")

    lines = [
        "% Table 1, written by figures/table1.py from figures/fig2_scores (do not edit by hand).",
        "% Needs booktabs and array. '--' = forecast not (yet) available.",
        r"\setlength{\tabcolsep}{4pt}% local to the enclosing table environment",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{64mm}rrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{WIS (\%) at a lead of} & \multicolumn{3}{c}{At a lead of one day} \\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-8}",
        r" & & & & & & \multicolumn{2}{c}{80\% interval} \\",
        r"\cmidrule(l){7-8}",
        r"Model & 1 day & 2 days & 7 days & 14 days & CRPS & coverage & width \\",
        r" & & & & & (\%) & (\%) & (kWh) \\",
    ]
    for r, title in F.ROLE_TITLES.items():
        lines += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\itshape {title}}} \\"]
        for key in [k for k in F.MODEL_ORDER if F.role(k) == r]:
            cells = [num(wis.loc[key, lead]) for lead in F.LEADS]
            if key in lead1.index:
                row = lead1.loc[key]
                cells += [num(row.crps), num(row.cover80, "{:.0f}"), sig3(row.width80_kwh)]
            else:
                cells += [DASH] * 3
            lines.append(" & ".join([F.name(key, history=True), *cells]) + r" \\")

    chosen = comparators(wis[1].to_dict())
    lines += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\itshape Chronos-3 Large minus (WIS points; 95\% interval below)}"
        r" \\",
    ]
    for key in chosen:
        est, ci = [], []
        for lead in F.LEADS:
            p = pairs[pairs.lead.eq(lead) & pairs.a.eq(F.REFERENCE) & pairs.b.eq(key)]
            if p.empty:
                est.append(DASH)
                ci.append("")
            else:
                p = p.iloc[0]
                est.append(num(p.change))
                ci.append(rf"\footnotesize ({num(p.lo)}, {num(p.hi)})")
        lines.append(" & ".join([F.name(key), *est, "", "", ""]) + r" \\")
        lines.append(" & ".join(["", *ci, "", "", ""]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    OUT.write_text("\n".join(lines))
    print("wrote", OUT)
    print("contrast comparators:", [F.name(k) for k in chosen])


if __name__ == "__main__":
    main()
