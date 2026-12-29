"""Builds interventions_report.pdf (text, two figures, SHAP table) and shap_table.tex, with the layout of the live article (read only)."""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
HOME = HERE.parent
GROUPS = [("meter readings", "Meter readings"), ("time, weekday and lead time", "Time of day, weekday, season and lead time"), ("bank holidays", "Bank holidays"), ("temperature", "Temperature forecast"),
          ("irradiance", "Irradiance forecast"), ("humidity", "Humidity forecast"), ("wind", "Wind forecast"), ("rain", "Precipitation forecast")]  # fmt: skip
WHERE = ["all", "weekday", "weekend", "bank holiday", "cold", "moderate", "hot"]
MODELS = [("regression", "Linear regression"), ("lightgbm", "LightGBM")]
MORE = {
    "regression": "Linear regression",
    "lightgbm": "LightGBM",
    "timexer": "TimeXer",
    "chronos2": "Chronos-2",
    "base": "Chronos-3 Base",
    "large": "Chronos-3 Large",
}


def table():
    lines = []
    for m, name in MODELS:
        t = (
            pd.read_csv(HOME / f"shap/predictors_{m}_rich.csv")
            .query("level == 'group'")
            .pivot(index="name", columns="where", values="mean_abs")
        )
        lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{name}, all predictors}}}}\\\\")
        lines += [
            f"{label} & " + " & ".join(f"{t.loc[g, w]:.2f}" for w in WHERE) + "\\\\"
            for g, label in GROUPS
        ]
        lines.append("\\addlinespace[3pt]")
    rows = "\n".join(lines)
    return f"""\\begin{{table}}[!ht]
\\caption{{\\textbf{{SHAP values for the median forecast of linear regression and LightGBM.}}
Mean absolute value of the summed contributions of each group of predictors, in percent of the mean demand of each site. The sample has 222,872 half-hours of the test period and all seven lead days.
\\newline Cold and hot half-hours have a forecast temperature below the 5th or above the 95th percentile of the daily means of the site in the estimation period. Weekdays and weekends exclude bank holidays.}}
\\label{{tab:shapall}}
\\centering\\footnotesize
\\setlength{{\\tabcolsep}}{{2.4pt}}
\\renewcommand{{\\arraystretch}}{{1.12}}
\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}}lrrrrrrr}}
\\toprule
& &\\multicolumn{{3}}{{c}}{{Type of day}}&\\multicolumn{{3}}{{c}}{{Temperature forecast}}\\\\
\\cmidrule(lr){{3-5}}\\cmidrule(l){{6-8}}
Predictors & All & Weekday & Weekend & Bank holiday & Cold & Moderate & Hot\\\\
\\midrule
{rows}
\\bottomrule
\\end{{tabular*}}
\\end{{table}}
"""


live = (HOME.parent / "revision/main.tex").read_text()
head = live[: live.index("\\begin{document}")]
(HERE / "shap_table.tex").write_text(table())
text = (HERE / "interventions_report.tex").read_text()
for key, name in (
    ("%SHAPTEXT%", "shap_text"),
    ("%SHAPFIGURE%", "shap_figure"),
    ("%SHAPTABLE%", "shap_table"),
):
    text = text.replace(key, (HERE / f"{name}.tex").read_text().strip())
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    (work / "figures").mkdir()
    for f in (HOME / "figures/out").glob("int_*.pdf"):
        shutil.copy(f, work / "figures")
    more = "" if "booktabs" in head else "\\usepackage{booktabs}\n"
    (work / "proof.tex").write_text(
        head + more + "\\begin{document}\n\\nolinenumbers\n" + text + "\\end{document}\n"
    )
    for _ in range(3):
        r = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "proof.tex"],
            cwd=work,
            capture_output=True,
            text=True,
            errors="replace",
        )
    log = [
        line
        for line in r.stdout.splitlines()
        if re.match(r"!|Overfull|LaTeX Warning", line)
        or "missing" in line
        or "Float too large" in line
    ]
    print(
        "\n".join(log[:15]) or "no warnings",
        "|",
        next((line for line in r.stdout.splitlines() if "Output written" in line), "no output"),
    )
    shutil.copy(work / "proof.pdf", HERE / "interventions_report.pdf")
