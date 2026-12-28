"""Fig. 5a: site mean CRPS in kW against gross internal area (see ``_fig5ab.py``)."""

from _fig5 import cadence
from _fig5ab import draw

if __name__ == "__main__":
    draw("kw", "fig5a_kw", cadence())
