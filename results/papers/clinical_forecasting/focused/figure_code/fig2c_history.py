"""Fig. 4c (float fig2_float): how much the meter history and the model size matter to Chronos-3,
site by site, at each lead. Same design, axes and y-range as b.

At each lead (1, 2, 7 and 14 days), the distribution across the 77 sites of the paired difference
"comparator minus Chronos-3 Large with 32,768 half-hours" in CRPS percentage points, for Chronos-3
Large with 672 half-hours (two weeks) and with 8,192 half-hours (about 24 weeks) of history, and
for Chronos-3 Base with 32,768 half-hours (all models with meter readings alone). Violin, one point
per site, median, equal-site mean (white diamond) with its 95% interval from 3,999 paired resamples
of 14-day blocks. Positive values favour the longer history (or the larger model).

Colours: the Chronos family is blue (foundation role); within it, lightness separates the three
comparators (light and mid tints of the foundation blue for 672 and 8,192 half-hours, a dark shade
for Chronos-3 Base). The full foundation blue stays Chronos-3 Large with 32,768 half-hours, the
zero line here and in b and d and the line in e; this panel's key lists it.

Scores, cache and assertions as in b (``_benchmark``). The one-day means are the draft's
0.84 (two weeks) and 0.05 points (Base); the other leads are new (Supplementary Table 1 differences).
"""

import _benchmark as B

NAME = "fig2c_history"


def main():
    comps = B.COMPARATORS_C
    handles = [B.model_handle(k) for k in comps] + [B.reference_handle()]
    labels = [B.NAME[k] for k in comps] + [B.NAME[B.REFERENCE]]
    B.by_lead(NAME, comps, handles, labels, align="left")


if __name__ == "__main__":
    main()
