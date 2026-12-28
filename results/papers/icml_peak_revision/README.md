# Calibrating electricity demand trajectories for peaks and ramps

[Anonymous manuscript](main.pdf) · [Overleaf source](icml2027_source.zip) · [Reproduction archive](reproduction.zip)

The paper is a separate application-driven ICML draft. It has eight pages of main text, four vector figures, two unnumbered statements, the references and six appendices. Open main.tex in Overleaf with pdfLaTeX. The body and appendices are in main.tex and supplements.tex. Both archives omit individual meter readings, forecasts and calibration maps.

## What changed after review

The earlier manuscript centred on a reduction in ramp CRPS from smoothing trajectories that used historical ranks. PathFM gave a lower ramp score than that fitted revision in all seven public development panels. Two and eight smoothing passes both worsened the original PathFM score on all seven. Table 4 reports the reference forecasts and the sensitivity to smoothing.

The revised question concerns the information that a forecast can preserve when two of its outputs need correction. The peak reduction under every fixed schedule is equivalent to the hourly excess above the smallest feasible import limit. For a prescribed capacity and largest ramp, Theorem 3.4 finds the closest compatible trajectory in maximum absolute distance. This result allows the hour of the largest change to move. A separate set of linear programs checks the formula on small examples.

The regional study evaluates the capacity correction against 3,423 subsequent forecasts in Ontario and Brazil. The local comparison specification preceded the first scores on these panels. The model forecasts and historical observations already existed. The joint revision, reweighting, schedule comparisons and other sensitivities are exploratory. Earlier development results informed the selection of PathFM.

## How to read the results

* **Capacity risk.** Figure 2 and Table 1 show that the revised 90th percentiles miss less often, with higher proposed import limits. Table 7 gives the size of the increase, realised overrun and quantile loss. The intervals for the change in quantile loss include zero in both panels.
* **Accuracy at clinical sites.** Table 2 and Figure 3 separate the benefit of the rank adjustment from the choice of trajectory construction. At SENSE sites, the affine correction and the joint revision give similar ramp CRPS. The joint revision avoids most of the deterioration in hourly CRPS. The best comparator, reweighting the original trajectories, gives similar target scores. The result also depends on ensemble size.
* **Decisions.** Figure 4 and Table 13 measure how much the chosen discharge block changes. The joint revision preserves the original schedule exactly. Reweighting changes the preferred schedule in 47.4% of clinical site weeks after equal weighting of sites. There is no clear evidence of higher mean realised reduction from preserving that choice.

## Remaining scientific issue

The geographic comparison tests the scalar capacity correction. The joint algorithm was developed after those scores were known. The clearest further test is a new panel or subsequent meter period that compares joint revision with whole-trajectory reweighting under a specified requirement to retain the estimated benefits of discharge. A field study or operational replay with observed battery constraints and tariffs would be needed for a savings claim. No result in this study measures actual battery operation.

## Checks and submission

The reproduction archive contains the local analysis record and hashes, scripts to obtain the public data, instructions for the model forecasts, summary tables and independent mathematical checks. The archived model inputs and forecasts were checked against their fingerprints. The complete CPU analysis from the saved model forecasts was repeated for Brazil and GEFCom 2014 using the packaged commands. Full clinical replication requires licensed access.

Before any submission, the authors should review the proofs, the AI disclosure against all tools used, permission to report the SENSE summaries and the status of related submissions. The draft follows the [ICML 2027 author instructions](https://icml.cc/Conferences/2027/AuthorInstructions). No submission, commit or push accompanies this draft.
