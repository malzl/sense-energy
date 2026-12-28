# Alternative smoothing objectives

[convex.py](convex.py) augments the original nine alternatives with four, six and eight sweeps for the squared difference objective and one or two passes for absolute differences raised to powers four or eight. For these higher powers a linear assignment minimises the column cost. Every assignment retains the same peak response and marginal forecasts. The scripts check that each sweep leaves the objective unchanged or reduces it. We fit the original and expanded mixtures on training data only and reuse the test dates and paired weights.

The original nine alternatives suffice on most panels. In ERCOT the additional squared difference sweeps reduced ramp CRPS from 0.874 to 0.791 under the two-hour budget. Adding the higher powers gave 0.811. Neither expanded library improved British or continental European scores relative to the original nine in that comparison. These are exploratory sensitivities, with no change to the reported method.

    python convex.py box chronos proenfo_gfc12 proenfo_gfc14 proenfo_gfc17 ercot_1H entsoe_1H neso europe trusts sites
    python convex.py budget chronos proenfo_gfc12 proenfo_gfc14 proenfo_gfc17 ercot_1H entsoe_1H neso europe trusts sites
