"""Fig. 3d: visits and daily grid imports on ordinary weekdays by calendar month, 2024.

23 sites (22 in March), 5,568 site-days; same encoding as panel c, whose legend applies. The y
range is wider than in panel c because December visits reach 205 % at one site.
"""

import _visits
import numpy as np
from _descriptive import MONTH_LETTERS, N

if __name__ == "__main__":
    _visits.draw(
        "visits_month",
        N.LABELS["month"],
        MONTH_LETTERS,
        ylim=(30, 215),
        yticks=np.arange(50, 201, 50),
    )
