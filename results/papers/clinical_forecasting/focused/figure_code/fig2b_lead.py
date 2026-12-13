"""Fig. 4b (float fig2_float): how much worse three simpler forecasts score than Chronos-3 Large,
site by site, at each lead.

At each lead (1, 2, 7 and 14 days), for each comparator in the fixed order simple to complex
(weighted mean over eight weeks, rule grey; kernel density with holidays as Sundays, statistical
sky blue; LightGBM with 52 weeks and calendar fitted once, trained green), the distribution across
the 77 sites of the paired difference "comparator minus Chronos-3 Large" (meter readings alone,
32,768 half-hours) in CRPS percentage points: violin, one point per site, median (line in the
model's colour), and the equal-site mean (white diamond) with its 95% interval from 3,999 paired
resamples of 14-day blocks (black bar; hidden by the diamond where narrower). Positive values
favour Chronos-3 Large; the zero line is Chronos-3 Large itself (its blue line, key under c).

Scores are recomputed from the forecast files with the manuscript's recipe and cached
(``_benchmark``); every mean and interval is asserted against ``analysis/benchmark.csv``,
``analysis/pairs.csv``, the v2 score table and Supplementary Table 1. The y-axis (shared with c) is
linear within about one point of zero and logarithmic beyond (``_benchmark.transform``).

Key: the three comparators and the mean with its interval, flush right under b; c's key continues
it on the left under c. The comparators' fill-and-line handles are also the key of e.
"""

import _benchmark as B

NAME = "fig2b_lead"


def main():
    comps = B.COMPARATORS_B
    handles = [B.model_handle(k) for k in comps] + [B.mean_handle()]
    labels = [B.legend_text(B.NAME[k]) for k in comps] + ["mean and 95% interval"]
    B.by_lead(NAME, comps, handles, labels, align="right")


if __name__ == "__main__":
    main()
