# Updating electricity forecasts during the day

We compare the original forecast with an update issued after four hours of new observations. At each of five local times, 04:00, 08:00, 12:00, 16:00 and 20:00, the target is the reading for the interval ending one, two or four hours later. Each issue has its own preceding four hours. The inputs include features of the original forecast. No target after the forecast origin enters those features. [check.py](check.py) perturbs later observations and verifies invariant inputs, and checks empirical CRPS by direct enumeration.

## Clinical forecasts

The 77-site test includes 21,240 complete days and 106,200 issues. [Matched comparisons](scores/nhs_matched.csv) use all of them. The 28-day reissue runs Chronos-3 Large on up to 1,344 half hours. The model sees newly observed imports, while the bank holiday indicator and weather forecast retain the original information. The second reissue allows up to 32,768 half hours. After three initial GPU 1 chunks of 256 issues, the remaining chunks were processed in an order fixed by a random seed independent of the responses and scores. The clock cut-off therefore does not select on either forecast performance or the observed outcomes. The [coverage table](scores/long_coverage.csv) records the available sample. For the [longer comparison](scores/nhs_long.csv), we include a site day only when every method has all five issues. The original, shorter and longer forecasts are always paired on this subset.

We compute the empirical CRPS of 28 original or 25 updated equally weighted values, average over the 15 issue and lead pairs, and average equally over sites. Each score is scaled by 100 after normalisation by the site mean over complete days before the corresponding year. A lower score is better. The paired intervals use common 14-day time weights and trust weights. The 25 values correspond to probabilities 0.02 to 0.98 by steps of 0.04. A LightGBM model predicts every other probability and interpolates the rest.

The neural updates use three hidden layers of 64 units and three independent fits. Validation on 4,362 earlier site days selected 16 epochs for the residual correction and eight for the adaptive centre, after training on 19,205 earlier days. The final fit uses 23,640 eligible profiles. The residual correction predicts deviations from the original median, scaled according to the issued uncertainty and recent variability. The adaptive model also learns a weighted average of that median, the latest reading and the median plus the latest forecast error. The original and updated distributions have different numbers of atoms. The score compares the forecasts as issued.

Additional comparisons concern a Gaussian update, a Gaussian copula, conditional mixtures, linear updates, training with simulated outcomes and training with substitute forecasts built from past meter readings only. The [Portuguese test](scores/other_portugal.csv) applies updates learnt from 64 meters to another 259.

## Computation

Use a private RUN_CACHE directory with the source project and the original local daily panels. The steps for the clinical and Portuguese comparisons are below. The CPU analysis requires the project environment. The two reissues require the separate Chronos-3 environment and a GPU allocation. The historical GPU wrapper deliberately refuses to run on any device except GPU 1 and stops before the end of the allocated period. It cannot be used for a later allocation without updating the date. No checkpoint, issue, individual prediction or site label is distributed here.

    python check.py
    python train.py nhs 3
    python train.py electricity 3
    python tree.py nhs 4
    python tree.py electricity 4
    python condition.py nhs electricity
    python scenarios.py nhs
    REMOVE_COPIES=1 python scenarios.py electricity
    python surrogate.py
    bash queue.sh "$RUN_CACHE"
    python compare.py nhs --contexts 1344
    python compare.py electricity
    python proxies.py
    python other_meters.py
    python longcontext.py

The daily profiles and models are retrospective. The controls assume readings available through issue, with no delay. No decision or realised clinical outcome is evaluated here.

## Completed comparison

The longer reissue completed 102,360 of 106,200 issues. Discarding days with fewer than five issues left 102,300 issues over 20,460 days at all 77 sites, 18 trusts and 311 dates. The fraction of completed days ranged from 63.1% to 100% by site. The matched original CRPS was 8.644 compared with 8.648 in the complete clinical test set. The longer reissue achieved 6.823 against 7.042 for a residual network and 7.216 for the 28-day reissue. The difference from the residual network was −0.218 [−0.300, −0.153]. The difference favoured the longer history at 74 of 77 sites and at each of the one, two and four-hour leads. This reverses the comparison of the correction with a short model history.
