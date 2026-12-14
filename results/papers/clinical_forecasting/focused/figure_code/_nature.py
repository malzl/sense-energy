"""Shared style for the figures of the focused draft, Nature layout (2026-12-13).

Draft: ``results/papers/clinical_forecasting/focused`` (A4, 21 mm margins: text width 168 mm).

Principle: every panel is ONE plot in its own script (project figure specification), drawn at the
exact physical size at which LaTeX places it. ``panels.tex`` includes each PDF at its natural
size, so nothing is scaled and every font and line prints at its nominal size. Axes sit at fixed
margins inside the panel, so axes line up across a row of panels.

Typography (Nature guide: sans-serif, 5-7 pt text, 8 pt bold lower-case panel letters):
axis labels 7 pt, tick labels 6.5 pt, legend 7 pt, never bold; panel letters are set by LaTeX.
This replaces the specification's 8/7/7 pt, which assumed reduction in LaTeX (the old panels were
drawn at 3.5 in and printed at about 3.0 in, i.e. 6.9/6.0/6.0 pt in print).

Everything else follows the project specification (``sense_energy.visualization.style``): no
titles, panel letters, annotations or text boxes in the artwork; legend below, centred,
borderless, lower case, one fixed order; Okabe-Ito colours by role; shaded bands for
trajectories, error bars for isolated estimates; dashed grey reference lines only with a meaning.

Data: panel scripts read the frozen ``*_data.csv`` written next to the old panels (the numbers the
draft reports), never recompute results, and write ``out/<name>.pdf`` (vector, fonts embedded,
fixed size, no tight bounding box), ``out/<name>.png`` (600 dpi, white) and
``out/<name>_data.csv`` (the data as plotted). No site, trust or postcode in any output.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FOCUSED = HERE.parent  # the draft (do not write there; the swap is done by hand)
DRAFT = FOCUSED.parent  # results/papers/clinical_forecasting: frozen data of the old panels
ROOT = HERE.parents[4]  # repository root
V2_FIG = ROOT / "results/papers/advance_information_ncomms/figures"
for _p in (ROOT / "code/src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sense_energy.visualization import style as st  # noqa: E402

MM = 1 / 25.4  # inches per millimetre

# --------------------------------------------------------------------------- #
# Geometry (millimetres). Text width 168 mm: two panels of 81 mm with a 6 mm gap, three of 54 mm
# with 3 mm gaps, or one of 168 mm.
# --------------------------------------------------------------------------- #
TEXT_WIDTH = 168.0
WIDTHS = {"full": 168.0, "half": 81.0, "third": 54.0}
HEIGHT = 56.0  # default panel height (axes + tick labels + axis label + one legend row)
MARGIN = dict(left=13.0, right=2.5, top=2.0, bottom=10.0)  # default axes margins
LEGEND_ROW = 4.2  # extra bottom margin per legend row (mm)
LEGEND_GAP = 1.0  # gap between the x-axis label and the legend (mm)

# --------------------------------------------------------------------------- #
# Typography and marks at print size.
# --------------------------------------------------------------------------- #
FONT = {"label": 7.0, "tick": 6.5, "legend": 7.0}
LW = {"primary": 1.25, "secondary": 0.9, "reference": 0.6, "axis": 0.6, "tick": 0.6}
TICK_LENGTH = 2.5
MARKER = 3.5  # marker size (points)
MARKER_EDGE = 0.5
# Equal-area marker sizes: multiply MARKER by this for the shape (at equal size matplotlib's square
# and diamond cover 1.27 times the area of the circle and its triangles 0.64 times).
LINE_MARKER = (
    4.2  # markers sitting on data lines (about 1.5 mm): must stand clear of a 1.25 pt line
)
LINE_MARKER_EDGE = 0.35  # white edge of line markers (a thicker edge eats the fill)
MARKER_SCALE = {"o": 1.0, "s": 0.89, "D": 0.89, "^": 1.25, "v": 1.25}
BAND_ALPHA = 0.2
REFERENCE_LINE = dict(color="#7A7A7A", linewidth=LW["reference"], linestyle=(0, (3, 2)), zorder=1)
GRID = dict(linewidth=0.4, alpha=0.18, color="#000000")
# Panel letters drawn inside an artwork, only where LaTeX cannot set them (a multi-panel graphic
# included whole, e.g. a supplementary figure): the 8 pt bold of panels.tex.
LETTER = dict(fontsize=8.0, fontweight="bold")

# --------------------------------------------------------------------------- #
# Colours (Okabe-Ito, by conceptual role). One meaning per colour family across the draft.
# BINDING VOCABULARY (user, 2026-12-13: "always the same colours for the same thing"):
# * Site groups: in EVERY figure that splits sites, the three groups of GROUP3 with the shapes of
#   GROUP3_MARKER (colour and shape together). No two-way "inpatient" split: vermillion means
#   acute hospitals and nothing else (the two-way split GROUP2 was removed on 2026-12-13).
# * The shapes o, s and ^ belong to the site groups. Models never use them: a model is told apart
#   by its role colour (ROLE), by line style or by its position on a labelled axis. A mean with
#   its interval is MEAN_MARKER (white diamond) on a black interval bar.
# * Trusts and trust sizes: neutral greys (TRUST), never a hue (blue is the Chronos family).
# * Electricity imports shown against visits: IMPORT (grey); visits: VISITS (reddish purple).
#   Observed imports in a forecast plot: OBSERVED (black line).
# * Temperature: TEMPERATURE cold/hot; maps CMAP_TEMPERATURE (same end points) and CMAP_SPREAD for
#   the spread of an ensemble.
# * Distributions across sites or days: ``distribution`` (violin, points, mean and interval).
# --------------------------------------------------------------------------- #
C = st.COLORS
# Forecast models by role (as in the advance-information figures).
ROLE = {
    "rule": "#7A7A7A",  # reference rules (weekly analogue, weighted mean, ...)
    "statistical": C["sky_blue"],  # kernel density, LEAR, SARIMA, ridge
    "trained": C["bluish_green"],  # LightGBM
    "foundation": C["blue"],  # Chronos family
}
OBSERVED = "#000000"
# Site groups: always the three-way split.
GROUP3 = {"acute": C["vermillion"], "other inpatient": C["orange"], "other clinical": "#000000"}
GROUP3_ORDER = ["acute", "other inpatient", "other clinical"]
# Other series.
VISITS = C["reddish_purple"]  # mobile-phone visit counts
IMPORT = "#7A7A7A"  # electricity imports when shown against visits (black is other clinical)
TEMPERATURE = {"cold": "#2166AC", "hot": "#B2182B"}  # diverging pair (RdBu end points)
NEUTRAL = "#B8B8B8"  # zero effect, background points, secondary series
SECONDARY = "#7A7A7A"
# Redundant shape coding of site groups (colour-blind safety).
GROUP3_MARKER = {"acute": "o", "other inpatient": "s", "other clinical": "^"}
# Ordered categories that are not models or site groups (trust size, lead, history ...): one
# sequential hue, light to dark, never the model-role colours.
SEQUENTIAL3 = ["#9ECAE1", "#4292C6", "#08306B"]
# Two series that are not models (reference forecast, target ...), e.g. paired forest plots: one
# ink, filled marker for the main series, open marker (white face, ink edge) for the contrasting.
PAIR_INK = "#000000"
OPEN_FACE = "#FFFFFF"
OPEN_EDGE = 0.8  # edge width (points) of open markers
DODGE = 0.17  # vertical offset (row units) of the two series of a paired forest plot
# Map of the sites (Fig. 1a): grey land, white region boundaries, one dark neutral for the
# circles (they count sites of every group, so no group colour).
MAP = {"land": "#E2E2E2", "boundary": "#FFFFFF", "coast": "#A6A6A6", "sites": "#3A3A3A"}
# Periods of the forecast design and the 2024 visit window (record-coverage figure).
PERIOD = {
    "training": "#7A7A7A",
    "validation": "#B8B8B8",
    "test": "#000000",
    "2024 visit study": VISITS,
}
CMAP_SHARE = "magma"  # continuous shares 0-100 % (record coverage); a specification map
CMAP_TEMPERATURE = "RdBu_r"  # 2-m temperature maps; end points match TEMPERATURE
CMAP_SPREAD = "Greys"  # ensemble spread (standard deviation across members)
# Trusts: neutral greys only (light to dark for few to many sites).
TRUST = {"fill": "#B8B8B8", "ink": "#3A3A3A", "sizes": ["#C8C8C8", "#8C8C8C", "#3A3A3A"]}
# Mean and 95 % interval drawn over a distribution or alone (never a site-group shape).
MEAN_MARKER = dict(
    marker="D",
    markersize=3.4,
    markerfacecolor="#FFFFFF",
    markeredgecolor="#000000",
    markeredgewidth=0.7,
    linestyle="none",
    zorder=7,
)
INTERVAL = dict(color="#000000", linewidth=0.9, solid_capstyle="butt", zorder=6)

# --------------------------------------------------------------------------- #
# Axis wording, one string per quantity across all figures (sentence case, units in brackets).
# Use these; add a key here (not locally) when a new quantity appears.
# --------------------------------------------------------------------------- #
LABELS = {
    "crps": "CRPS (% of mean import)",
    "error_correlation": "Mean correlation of daily errors",
    "crps_change": "Change in CRPS (percentage points)",
    "import_kwh": "Import (kWh per half-hour)",
    "import_kw": "Mean import (kW)",
    "import_pct_weekday": "Daily import (% of weekday mean)",
    "local_time": "Local time",
    "lead": "Lead (days)",
    "history": "Meter history (half-hours)",
    "month": "Month",
    "coverage80": "Coverage of 80% interval (%)",
    "quantile_level": "Quantile level (%)",
    # Figs 1-2 and the coverage figure (descriptive panels).
    "floor_area": "Gross internal area (m²)",
    "profile_pct_weekday": "Import (% of weekday mean)",
    "day_blocks": "Day type, each from 00:00 to 24:00 local time",
    "peak_share": "Weekday peaks (% per hour)",
    "weekday": "Day of the week",
    "daily_pct_weekday": "Daily total (% of weekday mean)",
    "date": "Date",
    "site_order": "Site (by pre-test mean import)",
    "reading_share": "Original half-hours (% of day)",
    # Figs 4-5 and Supplementary Fig. (bank holidays, temperature, trusts).
    "holiday_order": "Weekday bank holiday (in date order)",
    "weekend_reduction": "Weekend reduction in daytime imports (%)",
    "import_difference": "Import difference (% of site mean)",
    "peak_gap": "Sum of site peaks minus coincident peak (% of sum of site peaks)",
    "days_exceeding": "Exceedance (% of days)",
    "crps_reduction": "Reduction in CRPS (percentage points)",
    "history_group_cold": "Site group by earlier import difference on cold days",
    "history_group_hot": "Site group by earlier import difference on hot days",
    # Fig. 3 (accuracy and calibration, float fig2_float).
    "crps_difference": "Difference in CRPS (percentage points)",
    "site_by_difference": "Site (by difference)",
    "quantile_excess": "Observed minus nominal share (percentage points)",
}

# --------------------------------------------------------------------------- #
# Forecast models: the draft's names (Table 1, Supplementary Table) -> (role in ROLE, marker).
# Colour by role; the marker tells models of one role apart (as in the advance-information
# figures). Draw and list them in this order (simple to complex), never by result.
# --------------------------------------------------------------------------- #
MODEL_STYLE = {  # (role, line style): no marker shapes (those belong to the site groups)
    "Weighted mean over eight weeks": ("rule", "-"),
    "Kernel density with holidays as Sundays": ("statistical", "-"),
    "LightGBM, 52 weeks and calendar": ("trained", "-"),
    "Chronos-2": ("foundation", (0, (3, 1.5))),
    "Chronos-3 Base": ("foundation", (0, (1, 1.2))),
    "Chronos-3 Large": ("foundation", "-"),
}
PRODUCT_NAMES = ("LightGBM", "Chronos", "LEAR")  # keep their capitals in lower-case legends


def configure() -> None:
    """Project specification rcParams, then the print-size overrides of this draft."""
    st.configure_matplotlib()
    mpl.rcParams.update(
        {
            "font.size": FONT["label"],
            "axes.labelsize": FONT["label"],
            "xtick.labelsize": FONT["tick"],
            "ytick.labelsize": FONT["tick"],
            "legend.fontsize": FONT["legend"],
            "axes.linewidth": LW["axis"],
            "xtick.major.width": LW["tick"],
            "ytick.major.width": LW["tick"],
            "xtick.minor.width": LW["tick"] * 0.8,
            "ytick.minor.width": LW["tick"] * 0.8,
            "xtick.major.size": TICK_LENGTH,
            "ytick.major.size": TICK_LENGTH,
            "xtick.minor.size": TICK_LENGTH * 0.6,
            "ytick.minor.size": TICK_LENGTH * 0.6,
            "xtick.major.pad": 2.0,
            "ytick.major.pad": 2.0,
            "axes.labelpad": 3.0,
            "lines.linewidth": LW["primary"],
            "lines.markersize": MARKER,
            "lines.markeredgewidth": MARKER_EDGE,
            "legend.handlelength": 1.8,
            "legend.handletextpad": 0.5,
            "legend.columnspacing": 1.2,
            "legend.borderaxespad": 0.0,
            "legend.borderpad": 0.0,
            "pdf.fonttype": 42,
            "savefig.transparent": True,
            "savefig.bbox": "standard",  # fixed physical size: never crop to a tight box
            "savefig.pad_inches": 0.0,
        }
    )


configure()


def panel(
    width: str | float = "half",
    height: float = HEIGHT,
    *,
    left: float | None = None,
    right: float | None = None,
    top: float | None = None,
    bottom: float | None = None,
    legend_rows: int = 0,
):
    """Figure of exact size (mm) with one axes at fixed margins (mm).

    ``width`` is "full", "half", "third" or a width in mm. ``legend_rows`` adds room below the
    x-axis label for a bottom legend (see ``legend_below``). Keep ``left`` equal for panels that
    share a row so that their axes align; increase it only for categorical labels.
    """
    w = WIDTHS[width] if isinstance(width, str) else float(width)
    m = dict(MARGIN)
    for k, v in dict(left=left, right=right, top=top, bottom=bottom).items():
        if v is not None:
            m[k] = v
    m["bottom"] += legend_rows * LEGEND_ROW + (LEGEND_GAP if legend_rows else 0.0)
    fig = plt.figure(figsize=(w * MM, height * MM))
    ax = fig.add_axes(
        [
            m["left"] / w,
            m["bottom"] / height,
            1 - (m["left"] + m["right"]) / w,
            1 - (m["bottom"] + m["top"]) / height,
        ]
    )
    fig._nature_margins = m  # used by legend_below
    fig._nature_size = (w, height)
    return fig, ax


def style_axis(ax, grid: str | None = None) -> None:
    """Spines left/bottom only; optional light major grid ('x', 'y' or 'both') behind the data."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(True, axis=grid, which="major", **GRID)
        ax.set_axisbelow(True)


def reference(ax, *, y: float | None = None, x: float | None = None) -> None:
    """Dashed grey reference line (zero, 100 % or nominal coverage)."""
    if y is not None:
        ax.axhline(y, **REFERENCE_LINE)
    if x is not None:
        ax.axvline(x, **REFERENCE_LINE)


def legend_below(fig, handles, labels, ncol: int | None = None, align: str = "center", **kw):
    """Borderless legend centred in the bottom margin, under the x-axis label.

    Place it at a fixed distance from the panel's bottom edge so that legends of panels in one
    row sit on one line. Entries in lower case except product names (LightGBM, Chronos-3 ...).
    ``align`` "right" or "left" sets it flush with the panel's right or left edge instead, so that
    the keys under two adjacent panels read as one key spanning the row.
    """
    w, h = fig._nature_size
    rows = max(
        1, round((fig._nature_margins["bottom"] - MARGIN["bottom"] - LEGEND_GAP) / LEGEND_ROW)
    )
    y = (rows * LEGEND_ROW + 0.3) / h
    x = {"center": 0.5, "left": 0.0, "right": 1.0}[align]
    return fig.legend(
        handles,
        labels,
        loc=f"upper {align}",
        bbox_to_anchor=(x, y),
        bbox_transform=fig.transFigure,
        ncol=ncol or len(labels),
        frameon=False,
        **kw,
    )


def _opaque_png(path) -> None:
    """Rewrite a PNG drawn on white as RGB: the alpha channel is all 255, so this is lossless and
    keeps the 600-dpi maps under the repository's 1 MB limit. Text metadata and dpi are kept."""
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    with Image.open(path) as im:
        im.load()
        if im.mode != "RGBA" or im.getchannel("A").getextrema() != (255, 255):
            return
        meta = PngInfo()
        for k, v in im.info.items():
            if isinstance(v, str):
                meta.add_text(k, v)
        rgb, dpi = im.convert("RGB"), im.info.get("dpi")
    rgb.save(path, optimize=True, pnginfo=meta, **({"dpi": dpi} if dpi else {}))


def save(
    fig, name: str, data: pd.DataFrame | None = None, png_dpi: int = 600, credit: str | None = None
) -> None:
    """Write out/<name>.pdf (fixed size), out/<name>.png and out/<name>_data.csv; close.

    ``credit``: a required data-supplier acknowledgement (e.g. the mobile-phone visit licence),
    written into the file metadata (PDF Subject, PNG Description), never into the artwork."""
    OUT.mkdir(exist_ok=True)
    pdf_meta = {"Subject": credit} if credit else None
    png_meta = {"Description": credit} if credit else None
    fig.savefig(OUT / f"{name}.pdf", transparent=True, bbox_inches=None, metadata=pdf_meta)
    fig.savefig(
        OUT / f"{name}.png",
        dpi=png_dpi,
        facecolor="white",
        transparent=False,
        bbox_inches=None,
        metadata=png_meta,
    )
    _opaque_png(OUT / f"{name}.png")
    if data is not None:
        data.to_csv(OUT / f"{name}_data.csv", index=False)
    plt.close(fig)
    w, h = fig._nature_size if hasattr(fig, "_nature_size") else (None, None)
    print(f"wrote {OUT / name}.pdf ({w} x {h} mm)")


def distribution(
    ax,
    pos: float,
    values,
    color: str,
    *,
    width: float = 0.72,
    mean: float | None = None,
    ci: tuple[float, float] | None = None,
    points: bool = True,
    violin: bool = True,
    median: bool = True,
    horizontal: bool = False,
    point_size: float = 1.7,
    point_colors=None,
    seed: int = 0,
    clip: tuple[float, float] | None = None,
) -> None:
    """One distribution at position ``pos``: violin (light fill), jittered points, median tick and,
    if given, the mean (white diamond) with its 95 % interval (black bar).

    ``values``: one value per unit (site, day ...). ``mean``/``ci``: the published estimate (pass
    the draft's numbers; the violin only shows the spread around it). ``point_colors``: one colour
    per value (e.g. GROUP3 colours) instead of ``color``. ``horizontal`` puts the value on the
    x-axis (rows of a forest-style panel). ``clip`` limits the kernel density to a value range.
    """
    import numpy as np

    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return
    rng = np.random.default_rng(seed)

    def xy(a, b):  # position axis a, value axis b
        return (b, a) if horizontal else (a, b)

    if violin and v.size >= 5 and np.ptp(v) > 0:
        from scipy.stats import gaussian_kde

        lo, hi = (v.min(), v.max()) if clip is None else clip
        grid = np.linspace(lo, hi, 200)
        dens = gaussian_kde(v)(grid)
        half = dens / dens.max() * width / 2
        a = np.concatenate([pos - half, (pos + half)[::-1]])
        b = np.concatenate([grid, grid[::-1]])
        ax.fill(*xy(a, b), facecolor=color, edgecolor="none", alpha=0.22, zorder=2)
    if points:
        jit = rng.uniform(-width * 0.26, width * 0.26, v.size)
        cols = (
            color
            if point_colors is None
            else np.asarray(point_colors)[np.isfinite(np.asarray(values, float))]
        )
        ax.scatter(
            *xy(pos + jit, v),
            s=point_size**2,
            c=cols,
            linewidths=0,
            alpha=0.7,
            zorder=3,
            rasterized=False,
        )
    if median:
        m = float(np.median(v))
        ax.plot(
            *xy(np.array([pos - width * 0.3, pos + width * 0.3]), np.array([m, m])),
            color=color,
            lw=LW["secondary"],
            solid_capstyle="butt",
            zorder=4,
        )
    if ci is not None:
        ax.plot(*xy(np.array([pos, pos]), np.array(ci, dtype=float)), **INTERVAL)
    if mean is not None:
        ax.plot(*xy(np.array([pos]), np.array([mean])), **MEAN_MARKER)
