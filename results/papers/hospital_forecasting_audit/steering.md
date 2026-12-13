# Can Chronos-3 use an event prior better than a calendar flag?

Technical appendix · 12 December 2026

**Test the incremental value of the event description, holding the underlying information fixed.** The current NHS evidence supports a numerical bank-holiday input. The open question is whether explicitly telling the model *when and by how much* import is likely to change improves on that signal and a transparent statistical correction. I would run one day-ahead study of special days. Extend it to planned generation outages only if independently recorded, time-stamped notices are available.

## What survives a check of the forecast archives

I re-scored the [stored forecasts](../../experiments/hospital_forecast/main/chronos3_calendar/scores.csv) with the [calendar experiment code](../../../code/scripts/hospital_forecast/chronos3_calendar_prior.py) and added a simple countercheck. On each historical weekday bank holiday, I divided each site’s observed import at each half-hour by its median at the corresponding local half-hour one to four weeks earlier, excluding holidays. I multiplied all quantiles of univariate Large by the median historical ratio at that half-hour, restricting the input to the preceding 32,768 slots. The rule uses at least two valid controls per ratio and three valid ratios per correction. Otherwise the forecast stays unchanged. These were audit choices made on a previously examined sample.

| Bank holiday | History only | History plus flag | Historical ratio applied to history only | Flag minus history |
|---|---:|---:|---:|---:|
| 25 Aug 2025 | 12.56 | 8.29 | 12.87 | −4.26 |
| 25 Dec 2025 | 14.58 | 10.61 | 15.03 | −3.96 |
| 26 Dec 2025 | 7.87 | 6.29 | 17.35 | −1.58 |
| 1 Jan 2026 | 12.53 | 7.28 | 13.78 | −5.25 |
| 3 Apr 2026 | 23.14 | 8.54 | 11.01 | −14.61 |
| 6 Apr 2026 | 20.49 | 9.32 | 11.22 | −11.17 |
| 4 May 2026 | 12.16 | 8.18 | 9.27 | −3.98 |
| **All seven dates** | **14.64** | **8.73** | **12.92** | **−5.91** |
| **Excluding both Easter dates** | **12.67** | **8.58** | **13.75** | **−4.10** |

Scores are site-scaled CRPS in percent, with differences in percentage points calculated before rounding. Following the existing score, pool losses and observed import within site, then average the site ratios. The total therefore differs from an arithmetic mean of rows. These runs use the same 13 probabilities, 32,768 half-hours, sign averaging off, and the archive’s clock convention. Reproduce the table below. The univariate and flagged results reproduce the existing numbers. The historical ratio is a new exploratory calculation. No new model weights were fit or run.

* **Signal.** The flag wins on all seven dates. Median forecast bias changes from +11.49% to −0.54%. The ratio changes it to −10.81%. A typical holiday reduction can overshoot the *remaining forecast error*, especially on Boxing Day. The [existing comparisons](../../experiments/hospital_forecast/main/chronos3_calendar/paired.csv) give 11.15% for calendar LightGBM, 12.90% for six Sundays and 11.44% for a 50–50 quantile average of Sundays and history only. On 100 ordinary site-days sampled over 89 dates, using the flag everywhere cost 0.064 points on average. Test switching it on only for known events.
* **Precision.** Seven dates comprise 210 site-days, 57 distinct sites and 9,858 scored half-hours. Six sites appear on all seven dates, and 16 sampled site-days lack at least one target. The same seed per date did not fix the panel because eligibility changed. The [reported resampling interval](../../experiments/hospital_forecast/main/chronos3_calendar/paired.csv) of −8.77 to −3.83 points resamples seven dates. Christmas and Easter each span linked dates. Display each date and leave out entire holiday periods in turn. More sites help describe heterogeneity, yet cannot supply additional independent holidays.
* **Selection.** The [script’s protocol](../../../code/scripts/hospital_forecast/chronos3_calendar_prior.py) records dropping the Christmas-period extension after inspecting December 2025 outcomes. A fixed bank-holiday calendar is defensible but the comparison is exploratory. The [main schedule](../../experiments/hospital_forecast/main/special_days/calendar.csv) contains just one bank holiday. Do not extrapolate the seven-date advantage to annual savings or add a holiday improvement onto the main score. Rebuild the clock and issue gates before confirming the result.

## What the model comparison does and does not identify

The [Large model card](https://huggingface.co/amazon/chronos-3-large) and the cached revision in [the loader](../../../code/scripts/hospital_forecast/chronos_full_context.py) agree on the Chronos-3 family’s limit of 32,768 half-hours (682⅔ days) and 103 quantiles versus 8,192 (170⅔ days) and 21 for Chronos-2. The [source inventory](https://huggingface.co/amazon/chronos-3-base/blob/main/TRAINING_DATA.md) lists NHS England statistics, NESO and London smart meters. The stated training cutoff of 15 January 2025 precedes the [main June 2025–May 2026 evaluation](../../../code/scripts/hospital_forecast/design.py). It follows the 2024 mobility evaluation. This does not establish exposure to SENSE readings. Document corpus overlap checks separately for each model and cohort. The [4 December 2026 release](https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language) postdates both periods, so these are retrospective replays. The vendor already demonstrates Austrian Easter load steering with historical magnitudes. The contribution here would be a controlled, multi-site test against a strong flag and the same prior encoded numerically.

**History and model size.** In the [five-lead scorecard](../../experiments/hospital_forecast/main/classic_benchmark/proper_scores/scores.csv), moving Large from 672 to 32,768 observations reduced site-scaled CRPS by 0.804 points at day 1 and 2.954 at day 14. At day 14, the full-history Base minus Large difference was 0.019 points ([interval −0.044 to 0.101](../../experiments/hospital_forecast/main/classic_benchmark/proper_scores/paired.csv)). At day 1 the full-history Large score is 8.569% on 103 knots and 8.540% on the common 13. The gain over the 10.199% calendar tree survives grid matching. Report coverage alongside the score. Large’s 80% interval covered 84.98% at day 1.

**One implementation confound.** [The replay](../../../code/scripts/hospital_forecast/chronos_native.py) leaves context upsampling at its default. In [version 3.0.0](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos3/pipeline.py), histories up to 1,024 steps receive fourfold upsampling if four times the prediction length fits in one pass. The pinned Large configuration permits 64 output patches of 16 steps. I reconstructed lead lengths of 63, 111, 159, 353 and 689 from the [issue windows](../../../code/scripts/hospital_forecast/horizon_design.py). The 672-step runs at leads 1–3 therefore change both history and resolution relative to long context. Days 7 and 14 avoid this problem. The zero-minimum exception to sign averaging affected none of the 5,038 common eligible histories checked at either length per lead.

**Do the missing interaction.** At day 1 compare Chronos-3 with the flag and without it at 672, 8,192 and 32,768 slots on the same origin–site pairs and fixed inference settings. Compare Chronos-2 at the two shared lengths. Report the paired difference between flag gains at long and short context. Count historical bank holidays actually observed for each case. With a short context the indicator may be constant until forecast time. As a sensitivity, retain the long load history but mask older holiday labels to the short visibility window. This separates access to labelled examples from extra meter history. The [2025–26 draft](../hospital_forecasting_ncomms/results.tex) compares short Chronos-2 and long Chronos-3, which alone cannot identify this interaction.

**Three different mechanisms.** The current calendar run supplies a binary past and future covariate. The [older attention experiment](../../experiments/attention_steering/paired_contrasts.csv) alters temporal donor weights inside other models. Doubling the odds in Chronos-2 increased mean scaled pinball loss by 0.0059 points on its own 5,343 hospital-days, while the selected adjustment tied native inference. [Its loss and date resampling](../../../code/scripts/research_scope/attention_report.py) differ from the main comparison. Chronos-3 text conditioning is a third mechanism. It combines an embedded statement with an event position row. None of the archived bank-holiday gains measures text conditioning.

## The smallest decisive steering experiment

Use [Arora and Taylor’s rule-based special-day approach](https://doi.org/10.1016/j.ejor.2017.08.056) as a benchmark. Separate the event and the first ordinary day back. Include a same-holiday or same-day-type analogue, and a calibrated calendar model with a special-day profile, as alternatives to the Sunday rule. Decide the event list, issue time, event window and estimator before accessing a fresh test period.

| Arm | Inputs and action | Contrast |
|---|---|---|
| A | History alone | Reference |
| B | A plus known calendar flag, past and future | B − A measures calendar information |
| C | B plus an explicit correction for the estimated remaining error | C − B tests the prior outside the foundation model |
| D | B plus a numerical event mask over the affected hours and a signed magnitude covariate | D − B tests a richer numerical input |
| E | B plus a local structured statement with the same timing and signed magnitude as D | E − D tests the conditioning interface. E − C tests whether it beats direct correction |
| F | Repeat E with magnitude set by an unrelated training episode or with a shifted event window | Negative controls for semantic direction and timing |

Use one frozen checkpoint, identical batches, target masks, imputation, quantiles and transformations throughout. If resources permit, also keep text without the calendar flag to diagnose double counting. The primary confirmation should compare E with the strongest of B, C and D chosen on development dates. Compare with B separately regardless of selection. Keep the 77-site cohort definition fixed and use all eligible sites per date plus a balanced-panel sensitivity. Add matched ordinary weekdays in the same season and a full-schedule evaluation of a prespecified switch between ordinary and event forecasting. Check availability and calibration failures by lead and trust.

### Estimate a residual prior without future information

1. Replay B at every eligible earlier special day with an expanding history truncated at each issue. Use only realised outcomes available before the next issue. For each fixed band, such as 08:00–16:00 local, compute the median of observed minus predicted median import, scaled by the site’s pre-issue mean. Estimate the typical residual for the event type using earlier sites and dates. Shrink site estimates toward that pooled residual and the pooled estimate toward zero. Choose shrinkage on earlier date blocks. In a held-out-trust test, estimate shared parameters from donor trusts only. Permit local historical residuals only in an explicitly labelled adaptation arm.
2. Convert the shrunk residual back to kWh per half-hour. For C add this signed shift to each forecast quantile over the affected hours, applying a zero floor if appropriate. For D supply the same timing and shift, with past covariates constructed as of their own earlier origins. For E encode its direction, duration and magnitude using the release’s statement schema. If the statement expresses height as a fraction of context range, divide the kWh shift by the range in the exact input window. Skip the shift when that range is zero. Keep the equivalent kWh values in the other arms. If historical support is too low or the residual is negligible under a frozen rule, use B. A rejection of steering is informative if E increases errors on dates where B is already well centred.
3. For an uncertain notice such as a planned generator stop, obtain notice time, version, cancellation, intended duration and independent generation readings. Compute the anticipated *loss of on-site generation* in kWh for each half-hour, using expected dispatch and interval overlap. For fixed end-use demand this increases grid import. Check export and storage constraints. Estimate a mixture of on-schedule, cancelled and delayed distributions using pre-issue information, combine their CDFs and invert. Compare with the corresponding transparent numerical scenario mixture. [Runs of unusually high import used to label stops](../../../code/scripts/drivers/plant/h2_chp_steps.py) select on the outcome. They cannot provide an ex-ante prompt or independent verification of a stop.
4. Save paired half-hourly losses, daily summaries, signed bias, upper-quantile pinball, interval scores, width and empirical coverage for every arm. Use fixed pre-test scale factors for inference and report kWh too. Treat each episode as a shared shock across sites and repeat with whole trusts omitted. Do not choose a prompt based on the seven reported dates. Confirm on new episodes with a documented materiality threshold and show compute time and failure frequency. If the gain over B disappears against C or D, report the value of the information and keep the simpler implementation.

### Use the steered distribution as a prior forecast

If E is directionally useful but overreacts, retain the whole forecast distribution. For each half-hour form the linear pool

\[
F_w(y) = (1-w)F_B(y)+wF_E(y),\qquad 0\le w\le 1.
\]

Estimate **one** weight across sites from earlier, out-of-sample event forecasts by minimizing mean CRPS with equal event weights. Include both endpoints and default to B when there are no earlier events. Freeze the weight before the evaluation episode and use B on ordinary days. Give the comparator equal flexibility by estimating a B–C pool on the same development data. Invert the pooled CDF to report quantiles. The weight describes predictive skill and has no automatic interpretation as an event probability or a Bayesian posterior. A probability of cancellation from notice records is a different quantity. With few independent events, this pooling extension belongs in sensitivity analysis.

### Implementation checks

The project environment contains Chronos 2.3.1. The separate replay environment contains [chronos-forecasting 3.0.0](https://pypi.org/project/chronos-forecasting/3.0.0/). Pin both packages, model weights, text encoder, PyTorch, dtype, device and configuration. The cached Large revision is `7145d9f8c5e26d06b13dd03a26cb3276e22be9f6`. The available Qwen3-Embedding-0.6B snapshot is `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`.

* Construct [ForecastTexts and Statement](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos3/text/translation.py) deterministically and embed locally with cached weights. Save the evidence timestamp, payload, hash and forecast origin per item. The documented Bedrock translator can receive dates and context statistics alongside notes. No external translation is necessary for this experiment. Keep governed information local.
* With text the [pipeline](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos3/pipeline.py) disables cross-learning, sign averaging, trend differencing and upsampling. In **all** matched arms call `predict_df` with `cross_learning=False`, `symmetric_averaging=False`, `trend_differencing=False` and `context_upsampling=False`. Use `text=notes` only for text arms. Check the no-text replay against its paired baseline, and keep the default pipeline as an additional practical comparator. Version 3.0.0 rejects simultaneous aggregation and text, so evaluate half-hour marginals first. For daily peaks use a separate direct maximum forecast or joint paths with verified dependence. Taking the maximum of marginal quantiles gives the [identical-rank special case](peak.md), which assumes a particular dependence structure.
* Step zero follows the last context timestamp. On the archived ordinary 48-slot holiday windows, the target spans **steps 15–62 inclusive**. Compute it from timestamps after resolving meter labels and lags. Never hard-code this offset on clock-change days. A negative-control unit test should move a statement by a half-hour and verify the corresponding position row moves. Mutating data after the issue must leave every input and prompt unchanged.

I tested the following synthetic alignment check against the installed package without loading weights. The duration and height are illustrative. This check verifies indexing only.

```python
import numpy as np
import pandas as pd
from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement
from chronos.chronos3.text._position_rows import position_row

cut = pd.Timestamp("2026-01-05 16:00")
event = Statement(
    type="level_shift",
    variate="target",
    episodes=((31, 46),),
    sentence=(
        "a temporary negative level shift, occurring at 31 steps into the "
        "forecast window, returning to the previous baseline 47 steps "
        "into the forecast window, with a height about 0.10 of the context range."
    ),
)
notes = ForecastTexts(
    freq="30min",
    prediction_length=63,
    text_version=1,
    items={"demo": ItemTranslation(cutoff=cut, statements=(event,))},
)
notes.check_window(
    freq="30min", prediction_length=63, item_ids=np.array(["demo"]), cutoffs=np.array([cut])
)
z = position_row(event, context_length=672, prediction_length=63)
np.testing.assert_array_equal(np.flatnonzero(z[672:]), np.arange(31, 47))
```

### Weather is still an open comparison

The [daily correction](../../../code/scripts/hospital_forecast/chronos3_pooled_correction.py) uses a realised ERA5 daily anomaly, one pooled slope and a common multiplicative change to every half-hour’s quantiles. Its [day-ahead score change](../../experiments/hospital_forecast/main/chronos3_pooled/paired.csv) was −0.006 points (−0.046 to 0.043). An oracle input in a restricted regression cannot bound what a time-varying input can contribute to another model. The correction targets a daily ratio involving the sum of half-hour medians, which need not equal the median of daily import. Test issued temperature as a numerical input to B on matched dates, with an earlier-origin residual model as a check. Compare temperature paths from the control run with compact ensemble summaries where available. Prioritise this before adding further model families.

## Reproduce the holiday countercheck

From the repository root, run the following Python block using `PYTHONPATH=code/scripts/hospital_forecast .venv/bin/python` with the project’s trusted local NPZ archives. It reads the saved predictions and applies the same scoring functions. Only historical, positive original observations enter the ratio. The archive's day mapping is retained to make comparisons exact.

```python
import numpy as np
import pandas as pd
import chronos3_calendar_prior as C

with np.load(C.OUT / "inputs.npz", allow_pickle=True) as f:
    a = {k: f[k] for k in ("day", "first", "last", "flag", "group", "site", "y", "n", "j")}
with np.load(C.STUDY / "panel.npz") as f:
    t = pd.DatetimeIndex(pd.to_datetime(f["utc"], utc=True)).tz_convert("Europe/London")
idx = np.flatnonzero(a["group"] == 0)
assert np.all(a["n"][idx] == 48)
assert np.all(a["first"][idx] - a["last"][idx] - 1 == 15)
d = pd.DataFrame({"site": a["site"][idx], "day": a["day"][idx]})
starts = np.flatnonzero((a["flag"] == 1) & (t.hour == 0) & (t.minute == 0) & (t.weekday < 5))
q0, q1 = (C._forecasts(v, len(a["day"])) for v in ("uni", "flag"))
q2 = q0.copy()
for i in idx:
    lo, hi, j = a["last"][i] - 32767, a["last"][i], a["j"][i]
    e = starts[(starts >= lo) & (starts + 47 <= hi)]
    h = e[:, None] + np.arange(48)
    offsets = np.arange(1, 5) * np.timedelta64(7, "D")
    prev = t[e].tz_localize(None).to_numpy()[:, None] - offsets
    pos = t.get_indexer(pd.DatetimeIndex(prev.ravel()).tz_localize("Europe/London"))
    assert np.all(pos >= 0)
    b = pos.reshape(len(e), 1, 4) + np.arange(48)[None, :, None]
    assert np.all(t.hour.to_numpy()[h][:, :, None] == t.hour.to_numpy()[b])
    obs = a["y"][:, j]
    ok = (b >= lo) & (a["flag"][b] == 0) & (obs[b] > 0)
    base = np.ma.median(np.ma.array(obs[b], mask=~ok), axis=2).filled(np.nan)
    ratios = np.divide(
        obs[h], base, out=np.full(h.shape, np.nan), where=(ok.sum(2) >= 2) & (obs[h] > 0)
    )
    scale = np.ma.median(np.ma.masked_invalid(ratios), axis=0).filled(1.0)
    scale[np.isfinite(ratios).sum(0) < 3] = 1.0
    q2[i, :48] *= scale[:, None]
for name, q in [("raw", q0), ("flag", q1), ("scale", q2)]:
    z = C._site_scores(q, a, a["group"] == 0).reset_index(drop=True)
    d["import"] = z.total
    d[name] = z.crps
    d[name + "_bias"] = z.bias


def estimate(df):
    g = df.groupby("site").sum(numeric_only=True)
    return 100 * g.div(g["import"], axis=0).mean()


print(estimate(d))
for day in sorted(d.day.unique()):
    print(day, estimate(d[d.day == day]).round(3).to_dict())
print("No Easter", estimate(d[~d.day.isin(["2026-04-03", "2026-04-06"])]))
```
