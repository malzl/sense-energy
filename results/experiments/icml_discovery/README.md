# Forecasting changes in electricity demand while preserving peak forecasts

[Research review](evidence.pdf) · [Public results](review/budget.csv) · [Paired comparisons](budget_controls/README.md) · [Reproduction on British data](reproduce_gb/README.md)

A weekly trajectory forecast can support both a discharge schedule and a forecast of the largest hourly change. In the example studied here, retaining the existing peak forecasts still permitted a median reduction of 33.7% in ramp CRPS across seven public panels. The comparison is with the initial historical error ranks. The median gain against an alternative joint forecast selected on validation data was 21.3%. Against a fitted mixture for ramps, the paired differences were inconclusive in every panel. This is exploratory evidence for the value of a compatibility constraint. It does not show general superiority in forecast accuracy or financial gains from preserving a schedule.

## Findings and evidence

| Question | Results and code |
|---|---|
| What must a joint forecast retain for all planned reductions? | [Identification and assignment proof](preserved/guarantee.md), [compatibility of time marginals](preserved/compatibility.md), [fixed schedules with recharge](schedules/README.md) |
| Could separately predicted ramps and peaks describe a common week? | [Necessary conditions](ramp_bounds/README.md), [empirical counts](review/conflict.csv), [exact finite support programmes](compatibility_lp/README.md) |
| How well does a constrained update work? | [Ramp CRPS with an energy budget](review/budget.csv), [paired controls](budget_controls/paired.csv), [power limits and all menu comparisons](review/weekly.csv), [direct schedule checks](preserved/budget_audit.csv) |
| Does the guarantee matter if we can penalise peak errors instead? | [Soft penalties](soft/results.md), [effects of alternative objectives](roughness/README.md), [SOCC comparison](copula_reference/README.md) |
| Are the results specific to one public benchmark? | [Official weekly windows and local forecasts](neural_load/README.md), [longer British and European periods](extended/README.md), [transfer to additional meters](portugal_weekly/README.md) |
| What does SENSE add? | [Clinical design](clinical_weekly/README.md), [sites](clinical_weekly/sites_budget_controls.csv), [trusts](clinical_weekly/trusts_budget_controls.csv), [daily forecasts](clinical_weekly/nhs_budget_controls.csv) |
| Do general scores always prefer the better decision? | [Counterexample with identical marginals](ordering/result.md), [wider joint forecast comparisons](dependence/README.md) |
| Do other directions merit a separate study? | [Intraday updates](update/README.md), [adaptive dispatch](online/DELIVERY.md), [detection of solar generation](counterfactual/DETECTION.md) |

## What the quantitative files mean

An observation is one series at one forecast origin. The public benchmark consists of 570 weekly observations on five fev-bench electricity tasks, 313 British weeks and 1,816 country weeks from 14 additional European countries. The largest ramp is the largest absolute difference of successive readings within a forecast horizon. A score of one corresponds to 1% of historical mean demand. The weekly normalisation uses the four preceding weeks. The daily SENSE comparison uses complete days before the corresponding study year. The score for the mean is proportional to the score for total energy on a fixed grid.

In most comparisons the columns mean and ref_mean give the two average scores. The column diff is the first minus the second. Low and high are endpoints of paired intervals for this absolute difference. Positive skill is 100 times one minus the ratio of the two scores. Intervals for skill cannot be recovered by simply dividing endpoints by the mean reference. The cost and attainment analyses use different units, defined in their own notes.

The primary method for this review is the fixed mixture subject to a power limit of 20% of recent mean demand and energy for two hours at that power. The energy can be split among periods. Most tables denote this revision by joint_fit in files ending in budget, or budget in the schedule comparisons. Joint_network denotes the optional conditional fit. Files named scores in preserved and clinical_weekly use only the indicated power limit. Earlier comparisons with the power limit alone are retained for transparency.

## Reproduction and data access

The [portable British example](reproduce_gb/README.md) is independent of the source project. It needs the public input files and a frozen checkpoint, and runs on a CPU. In a separate implementation we reproduced both British forecast archives byte for byte and verified the scores by direct enumeration of pairs. No SENSE data are required for that example or for the [small feasibility tests](compatibility_lp/README.md).

The larger archive is a project supplement for internal review. Scripts outside the portable example resolve earlier project code and input files relative to results/experiments/icml_discovery. In particular they refer to icml_spans, the earlier daily forecast archive, the hospital panel and locally stored public benchmark snapshots. They are not a standalone distribution of the source project. Use a private RUN_CACHE outside this directory for all case-level forecasts and fitted parameters. The shared tables contain aggregates. The SENSE records require approved access. No weights, licensed meter series or individual forecasts are included.

The review is separate from the manuscripts. For a build from these aggregate tables, use the project Python environment with NumPy, pandas and Matplotlib, and a TeX installation with TeX Gyre fonts. Run the following in review after the final paired long-history tables are available.

    python charts.py
    python conflict.py
    python local.py
    python long_result.py
    bash build.sh

## Scope of the evidence

We examined earlier results on some of the same observations during method development. The comparisons are exploratory, including those with chronological fitting and validation. The intervals condition on fitted forecasts, and the analysis does not correct for selection across experiments. Public archive availability and pretraining overlap are separate issues from chronological validation. SENSE is restricted. No controller was deployed, no effect of an energy intervention was identified and no cost or carbon savings are claimed.
