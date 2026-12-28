"""Fig. 5b: site mean CRPS in % of mean demand against gross internal area (see ``_fig5ab.py``)."""

from _fig5 import cadence
from _fig5ab import draw

if __name__ == "__main__":
    draw("pct", "fig5b_pct", cadence())
