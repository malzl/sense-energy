"""Fig. 3c: visits and daily grid imports by day of the week, 2024 (23 sites, 7,691 site-days).

Ordinary days only: bank holidays and the two clock-change Sundays are excluded. For each day,
the distribution across sites of visits (left) and imports (right), each in % of the site's own
mean on ordinary weekdays (see ``_visits``). This panel carries the legend of panels c and d.
"""

import _visits
import numpy as np
from _descriptive import N

if __name__ == "__main__":
    _visits.draw(
        "visits_week",
        N.LABELS["weekday"],
        list(_visits.WEEKDAYS),
        ylim=(15, 140),
        yticks=np.arange(25, 126, 25),
        legend=True,
    )
