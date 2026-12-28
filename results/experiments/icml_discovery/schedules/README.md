# Which schedules must keep their peak distribution?

Each weekly forecast supplies the same 28 values per hour throughout this comparison. We fit new static weights on the earlier period for each feasible set. The weights minimise scaled CRPS for mean demand and the largest absolute change in demand. The [derivation](../preserved/guarantee.md) covers a finite menu and continuous sets of fixed schedules. These are forecast transformations. There are no battery observations.

* **Power limit** permits any reduction between zero and 20% of recent mean demand in every period.
* **Power and energy limits** also limit total energy over the horizon to two hours at that power. This allows variable reductions and split schedules.
* **Fixed windows** permit no action, or one block of two hours at 20% or four hours at 10%, at any full start. Both blocks use equal energy. This is a smaller set than the continuous budget. Here we retain the response for that set only.
* **Fixed windows with recharge** require four consecutive hours immediately after the discharge at a constant charging rate. We assume a round trip efficiency of 90%, ignore other losses and require the entire cycle within the forecast. Each hour of recharge adds 0.1/0.9 times the reference mean. Include no action. The derivation does not assume that a working storage system could implement every schedule.
* **Unrestricted** retains the forecast at each hour but has no obligation to retain the peaks.

Under the power limit alone, the median reduction in ramp CRPS across the seven public panels was 29.0%. The corresponding reductions with the additional energy limit, fixed windows, fixed windows with recharge and unrestricted reassignment were 33.7%, 29.2%, 33.4% and 33.2%. A smaller set of restrictions need not improve the test performance of the fitted algorithm. The recharge case protects a different menu. It does not extend the guarantee of the discharge-only model.

The [algorithm](menu.py) verifies the general bound on random signed menus and checks exact hourly marginals and unchanged binding entries in all test batches. It checks every action on the first forecast of each batch in the fixed menu experiments. The [separate power and energy audit](../preserved/audit_budget.py) verifies all 332 discharge blocks in all nine alternatives for every member of every public forecast. It also computes losses for decisions at four quantiles. The public [review summary](../review/weekly.csv) reports the panel results.

    python menu.py verify
    python menu.py chronos proenfo_gfc12 proenfo_gfc14 proenfo_gfc17 ercot_1H entsoe_1H neso europe trusts sites
    python menu.py archive nhs electricity
