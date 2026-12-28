"""Panel rows of the new Figure 2 for proof copies of ``integrated/main.tex`` (no file is written).

    from proof_edit import PANELS, edit_fig2
    tex = edit_fig2(tex)   # then copy current/fig2/out/<name>.pdf for name in PANELS to figures/

Replaces the three panel rows of the ``fig:data`` float (map layout of the earlier proof) by

    a  fig2a_profiles                                    (168 x 68 mm)
    b  fig2b_services | c  fig2c_area | d  fig2d_capacity (3 x 54 x 50 mm)
       fig2_key, the common key of b-d, no letter         (168 x 9.5 mm)
    e  an empty, thinly framed reservation of E_HEIGHT_MM across the text width (content not yet
       chosen by the user; the frame is proof scaffolding, not artwork)

The caption is left as it is (the combined build reserves its measured height). E_HEIGHT_MM is the
space that remains on the float page once a, b-d, the key, the letter line of e and the reserved
caption are set, less 1 mm; ``build_page.py`` measures it with LaTeX and fails if it drifts.
"""

PANELS = ["fig2a_profiles", "fig2b_services", "fig2c_area", "fig2d_capacity", "fig2_key"]
E_HEIGHT_MM = 50.5

OLD_ROWS = (
    "\\panelrow{\\panel{a}{fig2a_services}\\hfill\\panel{b}{fig2b_map}}\n"
    "\\panelrow{\\panel{c}{fig2c_profiles_full}}\n"
    "\\panelrow{\\panel{d}{fig2d_area}\\hfill\\panel{e}{fig2e_capacity}}\n"
)
LETTER = "{\\sffamily\\bfseries\\fontsize{8}{9.6}\\selectfont\\strut e}\\par\\vspace{0.6pt}%\n"
KEY = (
    "\\panelrow{\\IfFileExists{figures/fig2_key.pdf}{\\includegraphics{figures/fig2_key.pdf}}"
    "{\\typeout{missing panel fig2_key}\\fbox{\\footnotesize missing panel \\detokenize{fig2_key}}}}\n"
)
RESERVED = (
    "\\panelrow{\\begin{minipage}[t]{\\textwidth}\\vspace{0pt}\\raggedright\n"
    + LETTER
    + "{\\color{black!25}\\setlength{\\fboxsep}{0pt}\\setlength{\\fboxrule}{0.4pt}%\n"
    "\\fbox{\\rule{0pt}{<E>mm}\\rule{\\dimexpr\\textwidth-0.8pt\\relax}{0pt}}}%\n"
    "\\end{minipage}}\n"
)


def rows(e_height_mm: float = E_HEIGHT_MM) -> str:
    return (
        "\\panelrow{\\panel{a}{fig2a_profiles}}\n"
        "\\panelrow{\\panel{b}{fig2b_services}\\hfill\\panel{c}{fig2c_area}"
        "\\hfill\\panel{d}{fig2d_capacity}}\n" + KEY + RESERVED.replace("<E>", f"{e_height_mm:g}")
    )


def edit_fig2(tex: str, e_height_mm: float = E_HEIGHT_MM) -> str:
    """``tex`` with the panel rows of ``fig:data`` replaced (asserts the old rows occur once,
    inside the float that carries ``\\label{fig:data}``)."""
    assert tex.count(OLD_ROWS) == 1, "panel rows of fig:data not found exactly once"
    at = tex.index(OLD_ROWS)
    start = tex.rindex("\\begin{figure}", 0, at)
    end = tex.index("\\end{figure}", at)
    assert "\\label{fig:data}" in tex[start:end], "old rows are not in the fig:data float"
    return tex.replace(OLD_ROWS, rows(e_height_mm), 1)
