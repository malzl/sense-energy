"""Fig. 4d: quantile reliability of the four methods, all 103 levels.

Source ``fig4d_reliability.csv``: for each method and level, the share of eligible observations at
or below the forecast quantile minus the stated probability (``deviation_pp``, percentage points),
pooled over all 336 leads and all issues (not site-weighted, unlike c). Positive: more
observations fell at or below the quantile than its probability. Tails kept (0.1-99.9%); fine
solid zero reference. Strokes as in a, no markers.
"""

from _fig4 import ERRORS, METHODS, N, cadence, data_dir, method_line, read, row_panel

NAME = "fig4d_reliability"
YLIM = (-12.5, 3.0)


def main():
    cad = cadence()
    r = read(data_dir(cad) / "fig4d_reliability.csv", cad)
    keys = [m[0] for m in METHODS]
    assert set(r.method) == set(keys) and r.groupby("method").size().eq(103).all()
    if cad in ERRORS:
        assert r.forecasts.eq(ERRORS[cad]).all()
    if cad == "24h":
        assert r.deviation_pp.min() < -11.3, "brief: range reaches about -11.4 pp"
    assert YLIM[0] <= -11.4 and YLIM[0] < r.deviation_pp.min() and r.deviation_pp.max() < YLIM[1]
    fig, ax = row_panel()
    ax.axhline(0.0, color="#B8B8B8", lw=0.5, zorder=1)
    for key in keys:
        d = r[r.method == key].sort_values("quantile_pct")
        method_line(
            ax, d.quantile_pct, d.deviation_pp, key, lw=N.LW["secondary"], markers=False, zorder=3
        )
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(*YLIM)
    ax.set_yticks([-12, -8, -4, 0])
    ax.set_xlabel(N.LABELS["quantile_level"])
    ax.set_ylabel("Observed minus stated\n(percentage points)", linespacing=1.1)
    N.save(fig, NAME, data=r[["method", "quantile_pct", "observed_pct", "deviation_pp"]].round(5))


if __name__ == "__main__":
    main()
