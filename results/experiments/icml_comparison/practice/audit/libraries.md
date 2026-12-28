# Training windows and backtests in 15 forecasting libraries

This file holds the evidence behind `libraries.csv`. For each library it records how training windows are drawn by default, the default training budget, whether the backtest tool can score an already fitted model on dates it was trained on, whether the code or documentation warns about that, and how in-sample forecasts are described. A forecast origin is the time at which a forecast is made.

The sources are the latest PyPI releases on 22 December 2026, read at the matching GitHub tag. Every statement carries one of three labels:

- READ: stated in the code or documentation at the cited lines.
- INFERRED: follows from the cited lines but is not stated there. Nothing was executed.
- NOT FOUND: a search found nothing. That is not proof that nothing exists.

## Results

| Library | Default training windows | Argument that can fix one origin per day | Scores a fitted model on its training dates | Warns |
|---|---|---|---|---|
| chronos-forecasting 3.0.0 | random origins | none | yes, through a benchmark helper | no |
| autogluon.timeseries 1.6.4 | random origins | none | yes | no |
| timesfm 3.0.2 (official example) | random origins | none | no backtest tool | |
| uni2ts 2.0.0 | every origin | `distance` | yes | no |
| granite-tsfm 0.3.12 | every origin | `stride` | no backtest tool | |
| toto-ts 0.2.0 | random origins | none | no, scores a reserved test split | |
| tirex-ts 1.4.2 | no public fine-tuning | | no backtest tool | |
| darts 0.48.1 | every origin | `stride` | yes, with `retrain=False` | only for conformal models |
| neuralforecast 3.4.1 | random subset of all windows | `step_size` | yes, with `use_fitted=True` | no |
| mlforecast 1.1.0 | one row per timestamp | none | no, always refits first | |
| skforecast 0.28.0 | one row per timestamp | none | yes, and documented | no |
| sktime 1.3.0 | one row per timestamp | none in `make_reduction` | yes, with `update_predict(update_params=False)` | no |
| gluonts 0.17.0 | random origins | none, but accepts a user's sampler | yes | no |
| prophet 1.6.0 | no windows | | no, always refits first | |
| nixtla 0.9.0 (TimeGPT client) | not documented | none in the request | yes, with `finetuned_model_id` | no |

**Default windows: 12 of 15 are random or exhaustive.** Six draw origins at random (chronos-forecasting, autogluon.timeseries, the TimesFM example, toto-ts, gluonts, neuralforecast). Three use every origin (uni2ts, granite-tsfm, darts). Three build one tabular row per timestamp (mlforecast, skforecast, sktime). None of these 12 trains at one origin per day by default, although the default search of most neuralforecast Auto models includes that choice for a one-day horizon. Of the other three, prophet has no windows, tirex-ts has no public fine-tuning, and TimeGPT does not document its sampling.

**One argument can fix the origin in 4 of 15:** uni2ts, granite-tsfm, darts and neuralforecast. That a value of one day does so follows from the index formulas (INFERRED). In neuralforecast, 30 of the 36 Auto models draw `step_size` from {1, horizon} in their default search. Two official tutorials on hourly load with a 24-hour horizon use that default, so on average half of their trials train at one origin per day (INFERRED).

**A fitted model can be scored on its training dates in 9 of 15.** skforecast documents this use. In the other eight, the tool takes a fitted model and data chosen by the user, and no code compares the two date ranges, so training dates are accepted (INFERRED). chronos-forecasting is the weakest case, because `predict_fev` serves a benchmark and is not a general backtest tool. Of the remaining six, mlforecast and prophet refit before they score, toto-ts scores only a reserved test split, and timesfm, granite-tsfm and tirex-ts have no backtest tool.

**None of these 9 tools warns,** neither at run time nor in the documentation of the function. For TimeGPT only the client could be checked. These are the nearest statements:

- darts: the conformal-model versions of `historical_forecasts`, `backtest` and `residuals` say that the series should not overlap the training series. The general versions do not. The `gridsearch` docstring says of fitted values that "one cannot see if the model is overfitting the series".
- skforecast: the guides on prediction intervals warn about in-sample residuals. The backtesting guide presents backtesting on training data as a way to spot overfitting and underfitting. The foundation-model guide has a data leakage warning, but about series that a model may have seen in pre-training.
- sktime: one splitter mentions leakage for in-sample horizons, and one tutorial calls in-sample tuning scores over-optimistic.
- autogluon.timeseries: the tutorial tells users to reserve test data.
- gluonts: the documentation of `split` says that its test windows contain no training data.
- TimeGPT: a draft page says "Avoid data leakage by not including future data when training", but the site configuration excludes that page from publication.

**In-sample forecasts are offered in 7 of 15:** neuralforecast, mlforecast, skforecast, sktime, darts, prophet and TimeGPT. No passage that documents them says that their errors are optimistic. The closest are the darts, skforecast and sktime statements above and a TimeGPT example page, which says that "the real test is forecasting future prices, not historical performance". Three skforecast guides recommend in-sample forecasts for judging accuracy. So do older TimeGPT notebooks, which were the source of an earlier documentation site; the current TimeGPT documentation does not.

**Four projects ship code that selects or scores on training dates:**

- timesfm: the fine-tuning example, and the Hugging Face notebook with the same recipe, choose the checkpoint on a window that the random training windows can include (INFERRED).
- granite-tsfm: the fine-tuning service validates on its training set when `fewshot_fraction` is below its default of 1.
- nixtla: an integration test scores a fine-tuned model on two windows, one of which lies inside the fine-tuning data (INFERRED).
- neuralforecast: the cross-validation guide reuses a model whose weights were already trained on part of the first scored fold (INFERRED).

## How the sources were read

Each release was downloaded as a wheel from PyPI and as source from GitHub at the release tag. The wheels match the checksums on PyPI, and every Python file that exists in both copies is identical. Nothing was imported or executed.

A script checked every quote against the cited lines and the limit of 40 words. Every cited file was fetched again from GitHub at its tag and is identical to the copy that was read. Quotes leave out line breaks, indentation and comment marks. A slash separates lines of code, which are not always adjacent, and three dots mark omitted text. GitHub does not display some large notebooks line by line; for those a raw link is given, with the same line numbers.

The cited pages of the documentation sites (AutoGluon, darts, neuralforecast, mlforecast, skforecast, sktime, prophet, TiRex and TimeGPT) are in the navigation of each site at the tag. Two TimeGPT exceptions are marked where they are cited: the older notebooks and one draft page.

Warnings were searched with the same 35 terms in every repository, ignoring case: in-sample, in_sample, insample, in sample, leak, overfit, over-fit, over fit, held-out, held out, heldout, hold-out, hold out, holdout, optimistic, unseen, not seen, never seen, already seen, has seen, seen during, out-of-sample, out of sample, training dates, training range, training period, training data, training set, used for training, used to train, trained on, contaminat, look-ahead, lookahead, look ahead. The search covered code, documentation, notebooks and configuration files. It skipped test folders and lines above 20,000 characters, which hold embedded images. Backtest functions were also read directly for date checks and calls that issue warnings.

| Library | Files | Hits | Hits read |
|---|---|---|---|
| chronos-forecasting | 72 | 24 | all |
| autogluon.timeseries (time series part) | 115 | 133 | all but bare code identifiers |
| timesfm | 120 | 12 | all |
| uni2ts | 182 | 13 | all |
| granite-tsfm | 246 | 318 | all but bare code identifiers |
| toto-ts | 81 | 34 | all |
| tirex-ts | 89 | 23 | all |
| darts | 247 | 755 | all but bare code identifiers |
| neuralforecast | 183 | 884 | all but bare code identifiers |
| mlforecast | 102 | 212 | all but bare code identifiers |
| skforecast | 913 | 2,883 | all in `model_selection`; elsewhere the strong terms |
| sktime | 1,522 | 1,442 | the strong terms, and in-sample passages in documentation and forecasting code |
| gluonts | 740 | 332 | all but bare code identifiers |
| prophet | 65 | 57 | all |
| nixtla | 293 | 248 | all but bare code identifiers |

The strong terms are leak, overfit, optimistic, unseen, seen, held-out, hold-out, contaminat, training dates, training range and look-ahead, with their spelling variants. The hits that were not read one by one are mostly "training data" and "training set" in argument descriptions.

## What this evidence cannot show

- It shows defaults and what the tools allow. It does not show how often practitioners fine-tune at one origin or backtest on training dates.
- TimeGPT is trained on the vendor's server. Its training windows, batch size, learning rate and any server-side check are unknown.
- INFERRED statements were not confirmed by running code. The ones that matter most are the effect of a one-day stride, the missing date checks, and the weights that neuralforecast carries over between fits.
- The hosted documentation was not compared with the documentation sources at the tags.
- The commercial fine-tuning service for TiRex was not examined.

## Evidence by library

### 1. chronos-forecasting 3.0.0

PyPI release of 2026-12-04. Source: [amazon-science/chronos-forecasting at tag v3.0.0](https://github.com/amazon-science/chronos-forecasting/tree/v3.0.0), commit `e92ce1f306e6`. Chronos2Pipeline.fit and predict_fev. Chronos-3 ships in the same package but cannot be fine-tuned.

**Default training windows.** Random origins. Each training sample picks a series at random and cuts it at a uniformly random time step [READ].

- READ. Training samples are cut at a uniformly random time step. `slice a random subsequence from the full series` / `slice_idx = np.random.randint(self.min_past, full_length - self.prediction_length + 1)` [src/chronos/chronos2/dataset.py L147-L148](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos2/dataset.py#L147-L148)
- READ. The series is drawn at random too. `input_idx = np.random.randint(len(self.inputs))` [src/chronos/chronos2/dataset.py L240](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos2/dataset.py#L240)
- READ. Validation data, if passed, are scored at the last window of each series. "slice the last window for validation" [src/chronos/chronos2/dataset.py L150-L151](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos2/dataset.py#L150-L151)
- READ. Chronos-3 cannot be fine-tuned with this release. `raise NotImplementedError("Fine-tuning Chronos-3 is not supported")` [src/chronos/chronos3/pipeline.py L132-L133](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos3/pipeline.py#L132-L133)

**Can one origin per day be fixed?** No option: fit() has no stride, window or origin argument [READ]. Workaround: pass series already cut to min_past + prediction_length, which leaves one possible cut point [INFERRED].

- READ. The only window arguments of fit() are the context length and the minimum history. `context_length: int | None = None,` / `min_past: int | None = None,` [src/chronos/chronos2/pipeline.py L103-L123](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos2/pipeline.py#L103-L123)
- INFERRED. With series of length min_past + prediction_length the random draw has one possible value, so pre-cut series imitate a fixed origin. `np.random.randint(self.min_past, full_length - self.prediction_length + 1)` [src/chronos/chronos2/dataset.py L148](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos2/dataset.py#L148)

**Default budget.** 1000 steps, batch of 256 series, learning rate 1e-6 with linear decay and no warm-up, all weights trained [READ]. The quickstart notebook uses 1000 steps, batch 32, learning rate 1e-5 [READ].

- READ. Defaults of fit(). `finetune_mode: Literal["full", "lora"] = "full",` / `learning_rate: float = 1e-6,` / `num_steps: int = 1000,` / `batch_size: int = 256,` [src/chronos/chronos2/pipeline.py L110-L115](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos2/pipeline.py#L110-L115)
- READ. The batch counts series and covariates. "the batch size here means the number of time series, including target(s) and covariates, which are input into the model" [src/chronos/chronos2/pipeline.py L152-L153](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos2/pipeline.py#L152-L153)
- READ. Schedule and optimiser. `lr_scheduler_type="linear",` / `warmup_steps=0,` / `optim="adamw_torch_fused",` [src/chronos/chronos2/pipeline.py L271-L273](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos2/pipeline.py#L271-L273)
- READ. The official quickstart uses a smaller batch and a larger learning rate. `num_steps=1000,` / `learning_rate=1e-5,` / `batch_size=32,` [notebooks/chronos-2-quickstart.ipynb L1603-L1611](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/notebooks/chronos-2-quickstart.ipynb?plain=1#L1603-L1611), [raw](https://raw.githubusercontent.com/amazon-science/chronos-forecasting/v3.0.0/notebooks/chronos-2-quickstart.ipynb)

**Backtest tool.** predict_fev(task): forecasts every evaluation window of a fev benchmark task with the pipeline it is called on. With finetune_kwargs it fine-tunes once, on the first window only [READ].

- READ. Purpose of predict_fev. "Make predictions for evaluation on a fev.Task." [src/chronos/chronos2/pipeline.py L967-L976](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos2/pipeline.py#L967-L976)
- READ. If fine-tuning is requested, it happens once. `if finetune_kwargs is not None:` / `only fine-tune the model on the first window` [src/chronos/chronos2/pipeline.py L1020-L1021](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos2/pipeline.py#L1020-L1021)

**Can it score a fitted model on its training dates?** Yes [INFERRED]. An already fine-tuned pipeline is used as it is, and it keeps no record of its training dates. The tool's own fine-tuning path does not leak, because later windows lie after the first.

- INFERRED. Without finetune_kwargs, every window is forecast by the pipeline the method is called on. If that pipeline was fine-tuned on those dates, they are scored; no date is compared. `pipeline = self` / `for window in task.iter_windows():` / `forecast_df = pipeline.predict_df(` [src/chronos/chronos2/pipeline.py L1019-L1045](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos2/pipeline.py#L1019-L1045)
- READ. The fine-tuned pipeline is built from the model alone. `finetuned_pipeline = Chronos2Pipeline(model=model)` [src/chronos/chronos2/pipeline.py L365](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos2/pipeline.py#L365)
- READ. Evaluation windows of a fev task move forward in time from the first cutoff. `return [self.initial_cutoff + window_idx * self.window_step_size for window_idx in range(self.num_windows)]` [autogluon/fev v0.11.1, src/fev/task.py L474](https://github.com/autogluon/fev/blob/v0.11.1/src/fev/task.py#L474)

**Warning about that.** NOT FOUND.

- NOT FOUND. No hit of the word search in this repository concerns scoring training dates (24 hits in 72 files, all read).

**In-sample forecasts.** NOT FOUND.

- NOT FOUND. No method or argument returns forecasts for training dates under that name (same search).

### 2. autogluon.timeseries 1.6.4

PyPI release of 2026-12-16. Source: [autogluon/autogluon at tag v1.6.4](https://github.com/autogluon/autogluon/tree/v1.6.4), commit `b4476e368aa6`. Fine-tuning of Chronos models and TimeSeriesPredictor.evaluate, backtest_predictions and leaderboard. Only timeseries/ and docs/tutorials/timeseries were searched.

**Default training windows.** Random origins. Chronos-2 goes through the fit() of chronos-forecasting; Chronos and Chronos-Bolt draw on average one random window per series in each pass over the data, with the GluonTS sampler [READ].

- READ. Dataset used to fine-tune Chronos and Chronos-Bolt. "When ``training``, random slices from the time series will be returned for training purposes. If ``validation``, the last slice of each time series returned in the original order." [timeseries/src/autogluon/timeseries/models/chronos/utils.py L86-L87](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/chronos/utils.py#L86-L87)
- READ. The sampler behind it. `"training": ExpectedNumInstanceSampler(` / `num_instances=1.0, min_future=self.prediction_length, min_instances=1` [timeseries/src/autogluon/timeseries/models/chronos/utils.py L112-L114](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/chronos/utils.py#L112-L114)
- READ. Chronos-2 is fine-tuned by the fit() of chronos-forecasting, with its random cut. `self._model_pipeline = self._model_pipeline.fit(` / `min_past=1,` [timeseries/src/autogluon/timeseries/models/chronos/chronos2.py L384-L400](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/chronos/chronos2.py#L384-L400)

**Can one origin per day be fixed?** No option: the permitted Chronos-2 hyperparameters contain no stride, window or origin [READ].

- READ. The list of permitted hyperparameters has steps, batch size and context length, but nothing about window positions. `"fine_tune_steps",` / `"fine_tune_batch_size",` / `"fine_tune_context_length",` [timeseries/src/autogluon/timeseries/models/chronos/chronos2.py L191-L211](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/chronos/chronos2.py#L191-L211)

**Default budget.** Chronos-2: LoRA, 1000 steps, batch 32, learning rate 1e-5. Chronos and Chronos-Bolt: 1000 steps, batch 32, learning rate 1e-5, linear decay. Fine-tuning is off unless requested [READ].

- READ. Chronos-2 defaults. `"fine_tune": False,` / `"fine_tune_mode": "lora",` / `"fine_tune_lr": 1e-5,` / `"fine_tune_steps": 1000,` / `"fine_tune_batch_size": 32,` [timeseries/src/autogluon/timeseries/models/chronos/chronos2.py L176-L182](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/chronos/chronos2.py#L176-L182)
- READ. Chronos and Chronos-Bolt defaults. `"fine_tune_lr": 1e-5,` / `"fine_tune_steps": 1000,` / `"fine_tune_batch_size": 32,` [timeseries/src/autogluon/timeseries/models/chronos/model.py L370-L372](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/chronos/model.py#L370-L372)
- READ. Their schedule. `lr_scheduler_type="linear",` / `warmup_steps=0,` [timeseries/src/autogluon/timeseries/models/chronos/model.py L408-L409](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/chronos/model.py#L408-L409)

**Backtest tool.** evaluate(), backtest_predictions(), leaderboard(): score data passed by the user with the fitted models, without refitting. Inside fit(), models are refitted for each validation window by default [READ].

- READ. What evaluate() does. "This method measures the forecast accuracy using the last ``self.prediction_length`` time steps of each time series in ``data`` as a hold-out set." [timeseries/src/autogluon/timeseries/predictor.py L1287-L1288](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/predictor.py#L1287-L1288)
- READ. What backtest_predictions() does with user data. "Otherwise, generates new predictions by splitting ``data`` into multiple windows using an expanding window strategy." [timeseries/src/autogluon/timeseries/predictor.py L1111-L1112](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/predictor.py#L1111-L1112)
- READ. Refitting happens inside fit(). "By default, ``refit_every_n_windows=1``, i.e., all models will be refit for each validation window." [timeseries/src/autogluon/timeseries/predictor.py L700-L701](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/predictor.py#L700-L701)

**Can it score a fitted model on its training dates?** Yes: no refit and no date check in the code [READ], so passing the training data scores training dates [INFERRED]. By default fit() reserves the last window for validation [READ]. Only earlier windows, reached with cutoff or num_val_windows, are then strictly in-sample, unless refit_full=True [INFERRED].

- READ. backtest_predictions() predicts each window with the trained models. The function contains no fit call and no comparison with training dates. `for past_data, full_data in splitter.split(data):` / `pred_dict, _ = self.get_model_pred_dict(` [timeseries/src/autogluon/timeseries/trainer/trainer.py L1007-L1027](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/trainer/trainer.py#L1007-L1027)
- READ. evaluate() does the same for one window. `predictions = self.predict(data=past_data, known_covariates=known_covariates, model=model, use_cache=use_cache)` [timeseries/src/autogluon/timeseries/trainer/trainer.py L849-L868](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/trainer/trainer.py#L849-L868)
- READ. cutoff moves the scored window back in time. "A *negative* integer less than or equal to ``-1 * prediction_length`` denoting the time step in ``data`` where the forecast evaluation starts" [timeseries/src/autogluon/timeseries/predictor.py L1318-L1322](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/predictor.py#L1318-L1322)
- READ. By default the last window of the training data is held back during fit(); refit_full=True trains on it as well. "If True, after training is complete, AutoGluon will attempt to re-train all models using all of training data (including the data initially reserved for validation)." [timeseries/src/autogluon/timeseries/predictor.py L702-L705](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/predictor.py#L702-L705)

**Warning about that.** NOT FOUND for these three methods; evaluate() calls the scored window a hold-out set without checking [READ]. The tutorial reserves test data [READ].

- NOT FOUND. No warning for evaluate(), backtest_predictions() or leaderboard() (133 hits in 115 files; all except bare code identifiers read).
- READ. Nearest remark, for feature_importance() only. "More accurate feature importances will be obtained from new data that was held-out during ``fit()``." [timeseries/src/autogluon/timeseries/predictor.py L1385](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/predictor.py#L1385)
- READ. The official tutorial reserves test data. "To measure how accurately `TimeSeriesPredictor` can forecast unseen time series, we need to reserve some test data that won't be used for training." [docs/tutorials/timeseries/forecasting-indepth.ipynb L749](https://github.com/autogluon/autogluon/blob/v1.6.4/docs/tutorials/timeseries/forecasting-indepth.ipynb?plain=1#L749)
- READ. Models refitted on all data get no validation score. "Models trained in this way will have the suffix '_FULL' and have NaN validation score." [timeseries/src/autogluon/timeseries/predictor.py L1909](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/predictor.py#L1909)

**In-sample forecasts.** NOT FOUND. backtest_predictions(data=None) returns saved validation predictions, not in-sample ones [READ].

- READ. Without data, backtest_predictions() returns predictions stored for the validation windows. "When ``data=None``, returns the predictions that were saved during training." [timeseries/src/autogluon/timeseries/predictor.py L1111](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/predictor.py#L1111)

### 3. timesfm 3.0.2

PyPI release of 2026-09-09. Source: [google-research/timesfm at tag v3.0.2](https://github.com/google-research/timesfm/tree/v3.0.2), commit `8cb0628371af`. The installed package has no training code, so the answers come from the official TimesFM 2.5 fine-tuning example in the repository, the Hugging Face notebook with the same recipe, and the legacy v1 folder.

**Default training windows.** Official example: random origins, 5,000 windows drawn before training starts. Legacy v1 code: every origin, stride 1 [READ].

- READ. The example's README. "each training example is a random `(context, horizon)` window sliced from one of the input series. This is more data-efficient than always using the same fixed window per series." [timesfm-forecasting/examples/finetuning/README.md L69-L72](https://github.com/google-research/timesfm/blob/v3.0.2/timesfm-forecasting/examples/finetuning/README.md?plain=1#L69-L72)
- READ. The code. `for _ in range(num_samples):` / `start = rng.integers(0, max_start + 1)` [timesfm-forecasting/examples/finetuning/finetune_lora.py L91-L96](https://github.com/google-research/timesfm/blob/v3.0.2/timesfm-forecasting/examples/finetuning/finetune_lora.py#L91-L96)
- READ. Legacy v1 example: every start index. `Prepare sliding window samples from the time series.` / `for start_idx in range(0, len(self.series) - total_length + 1):` [v1/src/finetuning/finetuning_example.py L78-L82](https://github.com/google-research/timesfm/blob/v3.0.2/v1/src/finetuning/finetuning_example.py#L78-L82)

**Can one origin per day be fixed?** No option: the example script has no stride, window or origin argument [READ].

- READ. The script's data arguments are lengths and a sample count. `p.add_argument("--context_len", type=int, default=64)` / `p.add_argument("--horizon_len", type=int, default=13)` / `p.add_argument("--num_samples", type=int, default=5000)` [timesfm-forecasting/examples/finetuning/finetune_lora.py L407-L427](https://github.com/google-research/timesfm/blob/v3.0.2/timesfm-forecasting/examples/finetuning/finetune_lora.py#L407-L427)

**Default budget.** Example: LoRA (rank 4), 10 epochs over 5,000 windows, batch 32, learning rate 1e-4, AdamW with cosine decay [READ]; about 1,560 steps [INFERRED].

- READ. Defaults of the script. `"--epochs", type=int, default=10` / `"--batch_size", type=int, default=32` / `"--lr", type=float, default=1e-4` / `"--lora_r", type=int, default=4` / `"--num_samples", type=int, default=5000` [timesfm-forecasting/examples/finetuning/finetune_lora.py L412-L420](https://github.com/google-research/timesfm/blob/v3.0.2/timesfm-forecasting/examples/finetuning/finetune_lora.py#L412-L420)
- READ. Schedule. `torch.optim.lr_scheduler.CosineAnnealingLR(` [timesfm-forecasting/examples/finetuning/finetune_lora.py L243-L245](https://github.com/google-research/timesfm/blob/v3.0.2/timesfm-forecasting/examples/finetuning/finetune_lora.py#L243-L245)
- INFERRED. Incomplete batches are dropped, so an epoch has 156 steps (5,000 / 32) and ten epochs have about 1,560. `train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True` [timesfm-forecasting/examples/finetuning/finetune_lora.py L225-L227](https://github.com/google-research/timesfm/blob/v3.0.2/timesfm-forecasting/examples/finetuning/finetune_lora.py#L225-L227)
- READ. Legacy v1 example. `batch_size=256,` / `num_epochs=5,` / `learning_rate=1e-4,` [v1/src/finetuning/finetuning_example.py L272-L274](https://github.com/google-research/timesfm/blob/v3.0.2/v1/src/finetuning/finetuning_example.py#L272-L274)

**Backtest tool.** NOT FOUND, neither in the package nor in the repository examples.

- NOT FOUND. No function for rolling or historical evaluation in the wheel or the examples. The script's evaluate() compares two models on one test window.

**Can it score a fitted model on its training dates?** No backtest tool. But the example keeps the checkpoint with the lowest loss on the last window of the same series it trains on [READ], and the random training windows can include that window [INFERRED]. Its final comparison uses a separate test file [READ].

- READ. Training and validation sets are built from the same series. `train_ds = TimeSeriesRandomWindowDataset(` / `all_series, context_len, horizon_len, num_samples=num_samples, seed=seed` / `val_ds = TimeSeriesLastWindowDataset(all_series, context_len, horizon_len)` [timesfm-forecasting/examples/finetuning/finetune_lora.py L176-L179](https://github.com/google-research/timesfm/blob/v3.0.2/timesfm-forecasting/examples/finetuning/finetune_lora.py#L176-L179)
- READ. Validation is the last window. "Validation dataset using the last window of each series." [timesfm-forecasting/examples/finetuning/finetune_lora.py L115-L116](https://github.com/google-research/timesfm/blob/v3.0.2/timesfm-forecasting/examples/finetuning/finetune_lora.py#L115-L116)
- READ. The checkpoint is chosen by that loss. `if avg_val_loss < best_val_loss:` / `best_val_loss = avg_val_loss` / `model.save_pretrained(args.output_dir)` [timesfm-forecasting/examples/finetuning/finetune_lora.py L305-L307](https://github.com/google-research/timesfm/blob/v3.0.2/timesfm-forecasting/examples/finetuning/finetune_lora.py#L305-L307)
- INFERRED. With 120 points, context 64 and horizon 13 there are 44 possible training windows. The targets of 13 of them overlap the validation target, and one is the validation window itself. "Each store has ~120 weekly data points" [timesfm-forecasting/examples/finetuning/finetune_lora.py L152-L153](https://github.com/google-research/timesfm/blob/v3.0.2/timesfm-forecasting/examples/finetuning/finetune_lora.py#L152-L153)
- READ. The Hugging Face notebook does the same. "Train: pre-sample random windows (like Chronos-2's random slicing) ... Val: last window from each store" [huggingface/notebooks, examples/timesfm2_5.ipynb L855-L858](https://github.com/huggingface/notebooks/blob/46cb539590c306b377e863901b130c5c9d855d73/examples/timesfm2_5.ipynb?plain=1#L855-L858), [raw](https://raw.githubusercontent.com/huggingface/notebooks/46cb539590c306b377e863901b130c5c9d855d73/examples/timesfm2_5.ipynb)
- READ. The final comparison reads a separate file. `sales_test_df = pd.read_parquet(` / `"retail_sales/test.parquet"` [timesfm-forecasting/examples/finetuning/finetune_lora.py L343-L346](https://github.com/google-research/timesfm/blob/v3.0.2/timesfm-forecasting/examples/finetuning/finetune_lora.py#L343-L346)

**Warning about that.** NOT FOUND.

- NOT FOUND. No hit concerns validation or scoring on training dates (12 hits in 120 files, all read).

**In-sample forecasts.** NOT FOUND.

- NOT FOUND. No method or argument returns forecasts for training dates (same search).

### 4. uni2ts 2.0.0

PyPI release of 2025-11-04. Source: [SalesforceAIResearch/uni2ts at tag 2.0.0](https://github.com/SalesforceAIResearch/uni2ts/tree/2.0.0), commit `8062ef5a5660`. Fine-tuning of Moirai 1.0-R and the evaluation functions. The command-line scripts in cli/ are in the repository but not in the installed package; the evaluation functions are in both.

**Default training windows.** Every origin, stride 1 (distance=1) [READ].

- READ. Builder of the fine-tuning windows. "By default, 'distance' is set to 1 for sliding window. A larger value can be used to reduce computational cost." [src/uni2ts/data/builder/simple.py L424-L438](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/src/uni2ts/data/builder/simple.py#L424-L438)
- READ. The fine-tuning guide. "We use distance=1 by default. For large datasets, one can set distance to a larger value to reduce the computational cost per epoch." [project/moirai-1/finetune_lsf/README.md L12](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/project/moirai-1/finetune_lsf/README.md?plain=1#L12)
- READ. Shipped training configuration. `distance: 1` [cli/conf/finetune/data/etth1.yaml L8](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/cli/conf/finetune/data/etth1.yaml#L8)

**Can one origin per day be fixed?** Yes: distance. The index formula shows that distance = steps per day leaves one origin per day [INFERRED]. The documentation suggests larger values to save compute [READ].

- INFERRED. The forecast start moves in multiples of distance, so a distance of one day keeps the time of day fixed. `fcst_start = self.context_length + window * self.distance` [src/uni2ts/transform/crop.py L181](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/src/uni2ts/transform/crop.py#L181)
- READ. Validation on 15-minute data ships with a stride of 25 steps. As 25 and 96 steps per day share no factor, these origins move through all times of day [INFERRED]. `distance: 25 # 6h 15min` [cli/conf/finetune/val_data/ettm1.yaml L9](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/cli/conf/finetune/val_data/ettm1.yaml#L9)

**Default budget.** Up to 200 epochs with early stopping (patience 3), batch 512, constant learning rate 5e-7 [READ].

- READ. Trainer configuration. `patience: 3` / `max_epochs: 200` [cli/conf/finetune/default.yaml L37-L44](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/cli/conf/finetune/default.yaml#L37-L44)
- READ. Batch size. `batch_size: 512` [cli/conf/finetune/default.yaml L51](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/cli/conf/finetune/default.yaml#L51)
- READ. Learning rate (small model). `lr: 5e-7` [cli/conf/finetune/model/moirai_1.0_R_small.yaml L32](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/cli/conf/finetune/model/moirai_1.0_R_small.yaml#L32)
- READ. Schedule. `SchedulerType.CONSTANT, # Use constant lr scheduler` [src/uni2ts/model/moirai/finetune.py L364-L366](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/src/uni2ts/model/moirai/finetune.py#L364-L366)

**Backtest tool.** evaluate_model(model, test_data), called by the script cli/eval.py with a fixed checkpoint; never refits [READ].

- READ. The evaluation function. "Evaluate ``model`` when applied to ``test_data``, according to ``metrics``." [src/uni2ts/eval_util/evaluation.py L228-L243](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/src/uni2ts/eval_util/evaluation.py#L228-L243)
- READ. The script passes a predictor made from a loaded checkpoint. `predictor = model.create_predictor(batch_size, cfg.device)` / `res = evaluate_model(` / `predictor,` / `test_data=test_data,` [cli/eval.py L48-L51](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/cli/eval.py#L48-L51)

**Can it score a fitted model on its training dates?** Yes [INFERRED]. get_custom_eval_dataset accepts any offset and nothing compares it with the training range. The shipped ETTh1 configurations place validation and evaluation after the training range [READ].

- INFERRED. The dataset helper takes any offset. No code compares it with the training range. `def get_custom_eval_dataset(` / `offset: int,` / `windows: int,` / `distance: int,` [src/uni2ts/eval_util/data.py L136-L153](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/src/uni2ts/eval_util/data.py#L136-L153)
- READ. Shipped training range for ETTh1. `train_length: 8640` [cli/conf/finetune/data/etth1.yaml L3](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/cli/conf/finetune/data/etth1.yaml#L3)
- READ. Shipped validation range for ETTh1, used during fine-tuning. `offset: 8640` / `eval_length: 2880` [cli/conf/finetune/val_data/etth1.yaml L3-L4](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/cli/conf/finetune/val_data/etth1.yaml#L3-L4)
- READ. Shipped evaluation range for ETTh1. `offset: 11520` [cli/conf/eval/data/etth1_val.yaml L1-L5](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/cli/conf/eval/data/etth1_val.yaml#L1-L5)
- READ. Without an offset the builder trains on everything. "If offset/date_offset is not provided, the whole data will be used for training." [src/uni2ts/data/builder/simple.py L545-L546](https://github.com/SalesforceAIResearch/uni2ts/blob/2.0.0/src/uni2ts/data/builder/simple.py#L545-L546)

**Warning about that.** NOT FOUND.

- NOT FOUND. No hit concerns scoring training dates (13 hits in 182 files, all read).

**In-sample forecasts.** NOT FOUND.

- NOT FOUND. No method or argument returns forecasts for training dates (same search).

### 5. granite-tsfm 0.3.12

PyPI release of 2026-10-29. Source: [ibm-granite/granite-tsfm at tag v0.3.12](https://github.com/ibm-granite/granite-tsfm/tree/v0.3.12), commit `599189263590`. get_datasets, the two TinyTimeMixer fine-tuning notebooks and the fine-tuning service. The notebooks and services/ are in the repository but not in the installed package.

**Default training windows.** Every origin, stride 1 [READ].

- READ. Documentation of get_datasets(). "Stride used for creating the datasets. It is applied to all of train, validation, and test. Defaults to 1." [tsfm_public/toolkit/time_series_preprocessor.py L986-L987](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/tsfm_public/toolkit/time_series_preprocessor.py#L986-L987)
- READ. Its signature. `split_config: Dict[str, Union[List[Union[int, float]], float]] = {"train": 0.7, "test": 0.2},` / `stride: int = 1,` [tsfm_public/toolkit/time_series_preprocessor.py L953-L965](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/tsfm_public/toolkit/time_series_preprocessor.py#L953-L965)

**Can one origin per day be fixed?** Yes: stride in get_datasets. The index formula shows that stride = steps per day leaves one origin per day [INFERRED]. The same stride is applied to training, validation and test data [READ].

- INFERRED. The window start is a multiple of the stride, so a stride of one day keeps the time of day fixed. `time_id = index * self.stride` [tsfm_public/toolkit/dataset.py L618](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/tsfm_public/toolkit/dataset.py#L618)

**Default budget.** Set by the user. Getting-started notebook: first 5% of the training data, backbone frozen, up to 50 epochs (patience 10), batch 64, learning rate 1e-3, one-cycle schedule. TTM-R3 notebook: 5 epochs, batch 64. Fine-tuning service: up to 100 epochs (patience 5), batch 32 [READ].

- READ. Getting-started notebook, function default. `num_epochs=50,` [notebooks/hfdemo/ttm_getting_started.ipynb L431](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/notebooks/hfdemo/ttm_getting_started.ipynb?plain=1#L431), [raw](https://raw.githubusercontent.com/ibm-granite/granite-tsfm/v0.3.12/notebooks/hfdemo/ttm_getting_started.ipynb)
- READ. Getting-started notebook, the call. `batch_size=64,` / `fewshot_percent=5,` / `learning_rate=0.001,` [notebooks/hfdemo/ttm_getting_started.ipynb L1057-L1064](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/notebooks/hfdemo/ttm_getting_started.ipynb?plain=1#L1057-L1064), [raw](https://raw.githubusercontent.com/ibm-granite/granite-tsfm/v0.3.12/notebooks/hfdemo/ttm_getting_started.ipynb)
- READ. Getting-started notebook, patience. `early_stopping_patience=10,` [notebooks/hfdemo/ttm_getting_started.ipynb L539](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/notebooks/hfdemo/ttm_getting_started.ipynb?plain=1#L539), [raw](https://raw.githubusercontent.com/ibm-granite/granite-tsfm/v0.3.12/notebooks/hfdemo/ttm_getting_started.ipynb)
- READ. Getting-started notebook, schedule. `scheduler = OneCycleLR(` [notebooks/hfdemo/ttm_getting_started.ipynb L546](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/notebooks/hfdemo/ttm_getting_started.ipynb?plain=1#L546), [raw](https://raw.githubusercontent.com/ibm-granite/granite-tsfm/v0.3.12/notebooks/hfdemo/ttm_getting_started.ipynb)
- READ. TTM-R3 notebook, function default. `num_epochs=5,` [notebooks/hfdemo/ttm_r3_finetune.ipynb L608](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/notebooks/hfdemo/ttm_r3_finetune.ipynb?plain=1#L608), [raw](https://raw.githubusercontent.com/ibm-granite/granite-tsfm/v0.3.12/notebooks/hfdemo/ttm_r3_finetune.ipynb)
- READ. TTM-R3 notebook, the call. Without a learning rate the notebook runs a finder. `batch_size=64,` / `fewshot_percent=5,` / `learning_rate=None,` [notebooks/hfdemo/ttm_r3_finetune.ipynb L1036-L1043](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/notebooks/hfdemo/ttm_r3_finetune.ipynb?plain=1#L1036-L1043), [raw](https://raw.githubusercontent.com/ibm-granite/granite-tsfm/v0.3.12/notebooks/hfdemo/ttm_r3_finetune.ipynb)
- READ. Fine-tuning service defaults. `num_train_epochs: int = 100` / `per_device_train_batch_size: int = 32` / `early_stopping: bool = True` / `early_stopping_patience: int = 5` [services/finetuning/tsfmfinetuning/ftpayloads.py L39-L45](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/services/finetuning/tsfmfinetuning/ftpayloads.py#L39-L45)

**Backtest tool.** No dedicated tool found. The notebooks score a chronological test split with the Hugging Face Trainer [READ].

- NOT FOUND. No rolling or historical evaluation function in tsfm_public.
- READ. The notebook scores the test split. `fewshot_output = finetune_forecast_trainer.evaluate(dset_test)` [notebooks/hfdemo/ttm_getting_started.ipynb L571](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/notebooks/hfdemo/ttm_getting_started.ipynb?plain=1#L571), [raw](https://raw.githubusercontent.com/ibm-granite/granite-tsfm/v0.3.12/notebooks/hfdemo/ttm_getting_started.ipynb)

**Can it score a fitted model on its training dates?** No backtest tool. But the fine-tuning service uses the training set as the validation set for early stopping and checkpoint choice when fewshot_fraction < 1 [READ].

- READ. Service: there are no validation data. `train_data = data` / `validation_data = None` [services/finetuning/tsfmfinetuning/tsfm_tuning_handler.py L190-L191](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/services/finetuning/tsfmfinetuning/tsfm_tuning_handler.py#L190-L191)
- READ. Service: the training set takes their place. `train_dataset = ForecastDFDataset(train_data, **dataset_spec)` / `ForecastDFDataset(validation_data, **dataset_spec) if validation_data else train_dataset` [services/finetuning/tsfmfinetuning/tsfm_tuning_handler.py L230-L233](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/services/finetuning/tsfmfinetuning/tsfm_tuning_handler.py#L230-L233)
- READ. Service: that set chooses the checkpoint. `load_best_model_at_end=True,` / `metric_for_best_model="eval_loss",` [services/finetuning/tsfmfinetuning/tsfm_tuning_handler.py L266-L267](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/services/finetuning/tsfmfinetuning/tsfm_tuning_handler.py#L266-L267)
- READ. Service: the branch runs only for fractions below 1. `if parameters.fewshot_fraction < 1:` [services/finetuning/tsfmfinetuning/tsfm_tuning_handler.py L221](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/services/finetuning/tsfmfinetuning/tsfm_tuning_handler.py#L221)
- INFERRED. The default fraction is 1.0. The function then never assigns the two datasets it uses later, so the default path would fail rather than validate on training data. Not executed. `fewshot_fraction: float = Field(` / `default=1.0,` [services/finetuning/tsfmfinetuning/ftpayloads.py L84-L87](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/services/finetuning/tsfmfinetuning/ftpayloads.py#L84-L87)

**Warning about that.** NOT FOUND.

- NOT FOUND. No hit concerns scoring training dates (318 hits in 246 files; all except bare code identifiers read).
- READ. Nearest remark, on interval width. "evaluating methods requires multiple held-out windows." [notebooks/hfdemo/probabilistic_ensemble_getting_started.ipynb L173](https://github.com/ibm-granite/granite-tsfm/blob/v0.3.12/notebooks/hfdemo/probabilistic_ensemble_getting_started.ipynb?plain=1#L173)

**In-sample forecasts.** NOT FOUND.

- NOT FOUND. No method or argument returns forecasts for training dates (same search).

### 6. toto-ts 0.2.0

PyPI release of 2026-02-26. Source: [DataDog/toto at tag v2.0.0](https://github.com/DataDog/toto/tree/v2.0.0), commit `db5372806bad`. Toto 1.0 fine-tuning. The repository tag v2.0.0 contains the same Python files as the toto-ts 0.2.0 wheel. Toto 2.0 has no fine-tuning yet.

**Default training windows.** Random origins (Toto 1.0): 100 random windows per series on average [READ].

- READ. Comment in the data module. "Training sampler: randomly sample windows rather than using a fixed rolling window. This provides data augmentation by exposing the model to different temporal positions each epoch, improving generalization when training data is limited." [toto/data/datamodule/finetune_datamodule.py L215-L217](https://github.com/DataDog/toto/blob/v2.0.0/toto/data/datamodule/finetune_datamodule.py#L215-L217)
- READ. Windows per series. `num_train_samples: 100 # number of instances to sample from each item in the dataset` [toto/scripts/configs/finetune_config.yaml L17](https://github.com/DataDog/toto/blob/v2.0.0/toto/scripts/configs/finetune_config.yaml#L17)
- READ. Toto 2.0 cannot be fine-tuned yet. "Fine-tuning and exogenous variable (EV) support are planned for a future 2.0 release but not yet available." [README.md L38](https://github.com/DataDog/toto/blob/v2.0.0/README.md?plain=1#L38)

**Can one origin per day be fixed?** No option: the data settings have no stride or origin [READ].

- READ. The data block of the configuration has a context length, batch sizes, a sample count and a row limit. `context_factor: 8` / `num_train_samples: 100` / `max_rows: 5000` [toto/scripts/configs/finetune_config.yaml L12-L20](https://github.com/DataDog/toto/blob/v2.0.0/toto/scripts/configs/finetune_config.yaml#L12-L20)

**Default budget.** 1,400 steps (1,000 linear warm-up, 200 constant, 200 decay), batch 16, learning rate 4e-5, minimum 1e-5 [READ].

- READ. Learning rate and schedule. `lr: 0.00004` / `min_lr: 0.00001` / `warmup_steps: 1000` / `stable_steps: 200` / `decay_steps: 200` [toto/scripts/configs/finetune_config.yaml L6-L10](https://github.com/DataDog/toto/blob/v2.0.0/toto/scripts/configs/finetune_config.yaml#L6-L10)
- READ. Batch size. `train_batch_size: 16` [toto/scripts/configs/finetune_config.yaml L14](https://github.com/DataDog/toto/blob/v2.0.0/toto/scripts/configs/finetune_config.yaml#L14)
- READ. Steps. `max_steps: 1400` [toto/scripts/configs/finetune_config.yaml L23](https://github.com/DataDog/toto/blob/v2.0.0/toto/scripts/configs/finetune_config.yaml#L23)

**Backtest tool.** evaluate_model() in toto/evaluation/fev, used by the fine-tuning benchmark: rolling windows with a fixed checkpoint, no refit [READ].

- READ. Purpose of evaluate_model(). "Evaluate the model across all rows in `data` and rolling windows, using batched forecasting." [toto/evaluation/fev/evaluate.py L474-L494](https://github.com/DataDog/toto/blob/v2.0.0/toto/evaluation/fev/evaluate.py#L474-L494)

**Can it score a fitted model on its training dates?** No. It always scores the last 10% of each series, which the fine-tuning split reserves for testing [READ].

- READ. Windows come from the test split only. "Compute rolling-window offsets within the test split." [toto/evaluation/fev/evaluate.py L258-L260](https://github.com/DataDog/toto/blob/v2.0.0/toto/evaluation/fev/evaluate.py#L258-L260)
- READ. Its size. `TEST_SPLIT_FRACTION = 0.1` [toto/evaluation/fev/evaluate.py L20](https://github.com/DataDog/toto/blob/v2.0.0/toto/evaluation/fev/evaluate.py#L20)
- READ. The training split leaves it out. "The last ~10% of each series is reserved for testing" [toto/data/datamodule/finetune_datamodule.py L66-L68](https://github.com/DataDog/toto/blob/v2.0.0/toto/data/datamodule/finetune_datamodule.py#L66-L68)

**Warning about that.** NOT FOUND, and not needed for this tool.

- NOT FOUND. No hit concerns scoring training dates (34 hits in 81 files, all read).

**In-sample forecasts.** NOT FOUND.

- NOT FOUND. No method or argument returns forecasts for training dates (same search).

### 7. tirex-ts 1.4.2

PyPI release of 2026-06-09. Source: [NX-AI/tirex at tag v1.4.2](https://github.com/NX-AI/tirex/tree/v1.4.2), commit `94475192e952`. The package offers zero-shot forecasting. Its only fit() methods train regression and classification heads. darts wraps TiRex and adds its own fine-tuning.

**Default training windows.** Not applicable: no public fine-tuning of the forecaster. The maintainers offer it as a commercial service [READ].

- READ. Answer to "How can I finetune TiRex on my own data?" "Fine-tuning is offered as a commercial service by [NXAI](https://nx-ai.com)." [docs/content/getting-started/faqs.md L50-L52](https://github.com/NX-AI/tirex/blob/v1.4.2/docs/content/getting-started/faqs.md?plain=1#L50-L52)
- READ. README. "Hence, you can use it without training on your own data." [README.md L92-L95](https://github.com/NX-AI/tirex/blob/v1.4.2/README.md?plain=1#L92-L95)

**Can one origin per day be fixed?** Not applicable.

**Default budget.** Not applicable.

**Backtest tool.** NOT FOUND. The evaluation guide defines metric functions only [READ].

- READ. The evaluation guide. "The metrics below capture different aspects of forecast quality and help you understand whether a model is fit for production or needs further tuning." [docs/content/how-to/evaluation.md L5-L9](https://github.com/NX-AI/tirex/blob/v1.4.2/docs/content/how-to/evaluation.md?plain=1#L5-L9)

**Can it score a fitted model on its training dates?** Not applicable.

**Warning about that.** Not applicable; none found.

- NOT FOUND. No hit concerns scoring training dates (23 hits in 89 files, all read).

**In-sample forecasts.** NOT FOUND.

- NOT FOUND. No method or argument returns forecasts for training dates (same search).

### 8. darts 0.48.1

PyPI release of 2026-10-16. Source: [unit8co/darts at tag 0.48.1](https://github.com/unit8co/darts/tree/0.48.1), commit `dcdde2414f07`. Torch and foundation models, historical_forecasts, backtest, residuals.

**Default training windows.** Every origin, stride 1, in shuffled order [READ].

- READ. User guide. "all sub-slices of length `input_chunk_length + output_chunk_length` in the provided series will be used for training." [docs/userguide/torch_forecasting_models.md L175](https://github.com/unit8co/darts/blob/0.48.1/docs/userguide/torch_forecasting_models.md?plain=1#L175)
- READ. Default of the sequential dataset. `stride: int = 1,` / `max_samples_per_ts: int | None = None,` [darts/utils/data/torch_datasets/training_dataset.py L346-L358](https://github.com/unit8co/darts/blob/0.48.1/darts/utils/data/torch_datasets/training_dataset.py#L346-L358)
- READ. Number of samples per series. `max_available_indices = max(len(ts) for ts in series) - size_of_both_chunks + 1` / `max_available_samples = ceil(max_available_indices / stride)` [darts/utils/data/torch_datasets/training_dataset.py L183-L184](https://github.com/unit8co/darts/blob/0.48.1/darts/utils/data/torch_datasets/training_dataset.py#L183-L184)
- READ. Batches are shuffled. `self.shuffle = dataloader_kwargs.pop("shuffle", True)` [darts/utils/data/torch_datasets/_data_module.py L51](https://github.com/unit8co/darts/blob/0.48.1/darts/utils/data/torch_datasets/_data_module.py#L51)

**Can one origin per day be fixed?** Yes: fit(stride=...). The index formula shows that stride = steps per day leaves one origin per day, counted back from the series end [INFERRED]. The docstring says to use it with caution, as it might introduce bias in the forecasts [READ].

- INFERRED. Samples are counted back from the series end in multiples of the stride, so a stride of one day keeps the time of day fixed. `len(series)` / `- (index - (series_idx * self.max_samples_per_ts))` / `% n_samples_in_ts` / `* self.stride` [darts/utils/data/torch_datasets/training_dataset.py L338-L343](https://github.com/unit8co/darts/blob/0.48.1/darts/utils/data/torch_datasets/training_dataset.py#L338-L343)
- READ. Docstring of fit(stride). "The same stride will be applied to both the training and evaluation set (if supplied). This should be used with caution as it might introduce bias in the forecasts." [darts/models/forecasting/torch_forecasting_model.py L1036-L1039](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/torch_forecasting_model.py#L1036-L1039)
- READ. The changelog names two uses. "This allows to reduce the size of the training set or apply elaborate training scenarios." [CHANGELOG.md L581](https://github.com/unit8co/darts/blob/0.48.1/CHANGELOG.md?plain=1#L581)

**Default budget.** 100 epochs, batch 32, Adam, no learning-rate schedule. Foundation models also default to 100 epochs, once fine-tuning is switched on [READ]. Learning rate: PyTorch's Adam default [INFERRED].

- READ. Defaults of all torch models. `batch_size: int = 32,` / `n_epochs: int = 100,` [darts/models/forecasting/torch_forecasting_model.py L142-L143](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/torch_forecasting_model.py#L142-L143)
- READ. Optimiser and schedule. No learning rate is set, so PyTorch's default applies [INFERRED]. `optimizer_cls: type[torch.optim.Optimizer] = torch.optim.Adam,` / `optimizer_kwargs: dict | None = None,` / `lr_scheduler_cls: torch.optim.lr_scheduler._LRScheduler | None = None,` [darts/models/forecasting/pl_forecasting_module.py L82-L84](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/pl_forecasting_module.py#L82-L84)
- READ. Foundation models. "Number of epochs over which to fine-tune the model. Default: ``100``." [darts/models/forecasting/foundation_model.py L57-L58](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/foundation_model.py#L57-L58)
- READ. Fine-tuning is off by default. "Set default fine-tuning to False for foundation models" [darts/models/forecasting/foundation_model.py L173-L175](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/foundation_model.py#L173-L175)

**Backtest tool.** historical_forecasts(), backtest(), residuals(). Default retrain=True refits at every step; retrain=False uses the fitted model [READ].

- READ. Default mode of historical_forecasts(). "Re-training Mode (Default, `retrain=True`): The model is re-trained at each step of the simulation" [darts/models/forecasting/forecasting_model.py L724-L725](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/forecasting_model.py#L724-L725)
- READ. The other mode. "Pre-trained Mode (`retrain=False`): The forecasts are generated at each step of the simulation without re-training. It is only supported for pre-trained global forecasting models." [darts/models/forecasting/forecasting_model.py L729-L730](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/forecasting_model.py#L729-L730)

**Can it score a fitted model on its training dates?** Yes, with retrain=False. By default scoring starts at the first predictable point of the series passed [READ], so passing the training series scores training dates [INFERRED].

- READ. The docstring presents evaluation over the whole series as a benefit. "This allows for an evaluation of the model's performance over the entire duration of the series, providing insights into its predictive accuracy and robustness across different historical periods." [darts/models/forecasting/forecasting_model.py L718-L720](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/forecasting_model.py#L718-L720)
- READ. Where scoring starts without a start argument. "If ``None``, the first prediction point will automatically be set to: ... the first predictable point if `retrain` is ``False``" [darts/models/forecasting/forecasting_model.py L790-L792](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/forecasting_model.py#L790-L792)
- INFERRED. With retrain=False the only check on the model is that it was fitted. No date is compared. `model must have been fitted if not retraining` / `if not model._fit_called and retrain is False:` [darts/utils/historical_forecasts/utils.py L411-L412](https://github.com/unit8co/darts/blob/0.48.1/darts/utils/historical_forecasts/utils.py#L411-L412)
- READ. The official covariates notebook scores validation dates. "we start at the beginning of the validation series (`start=val_air.start_time()`)." [examples/01-multi-time-series-and-covariates.ipynb L903](https://github.com/unit8co/darts/blob/0.48.1/examples/01-multi-time-series-and-covariates.ipynb?plain=1#L903), [raw](https://raw.githubusercontent.com/unit8co/darts/0.48.1/examples/01-multi-time-series-and-covariates.ipynb)

**Warning about that.** NOT FOUND in the three general methods. The conformal-model versions of the same methods say that the series should not overlap the training series [READ].

- NOT FOUND. No warning in historical_forecasts(), backtest() or residuals() of ordinary models (755 hits in 247 files; all except bare code identifiers read).
- READ. Conformal models, backtest(). The same sentence is in predict(), historical_forecasts() and residuals(). "The series should not have any overlap with the series used to train the forecasting model." [darts/models/forecasting/conformal_models.py L681-L683](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/conformal_models.py#L681-L683)
- READ. Conformal prediction notebook. "The `series` passed to the forecast methods **should not have any overlap** with the series used to **train** the forecasting model, since this will lead to overly optimistic prediction intervals." [examples/23-Conformal-Prediction-examples.ipynb L107](https://github.com/unit8co/darts/blob/0.48.1/examples/23-Conformal-Prediction-examples.ipynb?plain=1#L107), [raw](https://raw.githubusercontent.com/unit8co/darts/0.48.1/examples/23-Conformal-Prediction-examples.ipynb)
- READ. gridsearch(use_fitted_values=True). "Comparing with the fitted values can be a quick way to assess the model, but one cannot see if the model is overfitting the series." [darts/models/forecasting/forecasting_model.py L1715-L1716](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/forecasting_model.py#L1715-L1716)

**In-sample forecasts.** residuals(): documented as the difference from fitted values, approximated by historical forecasts [READ].

- READ. Docstring of residuals(). "the fitted values obtained by training the model on `series` (or using a pre-trained model with `retrain=False`). Not all models support fitted values, so we use historical forecasts as an approximation for them." [darts/models/forecasting/forecasting_model.py L2101-L2104](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/forecasting_model.py#L2101-L2104)

### 9. neuralforecast 3.4.1

PyPI release of 2026-12-14. Source: [Nixtla/neuralforecast at tag v3.4.1](https://github.com/Nixtla/neuralforecast/tree/v3.4.1), commit `fb253fc37971`. Window sampling in the base model, the Auto models, cross_validation and predict_insample. Counts over models come from parsing the 36 model constructors and the 36 Auto classes.

**Default training windows.** Random subset of all windows at stride 1 (step_size=1). But 30 of the 36 Auto models also try step_size = horizon in their default search [READ]; for hourly data and a 24-hour horizon that is one origin per day [INFERRED].

- READ. All windows are created at the model's step_size. `windows = temporal.unfold(` / `dimension=-1, size=window_size, step=self.step_size` [neuralforecast/common/_base_model.py L1342-L1344](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/common/_base_model.py#L1342-L1344)
- READ. Each training step uses a random subset. `w_idxs = torch.randperm(n_windows, device=windows_temporal.device)[` / `: self.windows_batch_size` [neuralforecast/common/_base_model.py L2457-L2459](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/common/_base_model.py#L2457-L2459)
- READ. Default in NHITS; the same in all 36 models. `start_padding_enabled=False,` / `step_size: int = 1,` [neuralforecast/models/nhits.py L276-L278](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/models/nhits.py#L276-L278)
- READ. Default search space of AutoNHITS. The same line is in 30 of 36 Auto classes; it is missing in AutoRNN, AutoLSTM, AutoGRU, AutoTCN, AutoDilatedRNN and AutoHINT. `config["step_size"] = tune.choice([1, h])` [neuralforecast/auto.py L957-L967](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/auto.py#L957-L967)
- READ. That search space is used when no config is given. `if config is None:` / `config = self.get_default_config(h=h, backend=backend)` [neuralforecast/auto.py L932-L934](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/auto.py#L932-L934)
- READ. The official tutorial on daily demand peaks (hourly load, 24-hour horizon) relies on it. `models = [AutoNHITS(h=24,` / `config=None, # Uses default config` / `num_samples=10` / `freq='h',` [nbs/docs/use-cases/electricity_peak_forecasting.ipynb L197-L225](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/nbs/docs/use-cases/electricity_peak_forecasting.ipynb?plain=1#L197-L225)
- READ. So does the TFT tutorial on the same hourly series. `horizon = 24` / `models = [AutoTFT(h=horizon,` / `config=None,` / `num_samples=3)]` / `freq='h')` [nbs/docs/tutorials/forecasting_tft.ipynb L216-L283](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/nbs/docs/tutorials/forecasting_tft.ipynb?plain=1#L216-L283)
- INFERRED. Each trial draws step_size at random from {1, 24}, so on average half of the trials train on one origin per day. Validation windows use the same stride. `predict_step_size = self.step_size` [neuralforecast/common/_base_model.py L1422-L1424](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/common/_base_model.py#L1422-L1424)

**Can one origin per day be fixed?** Yes: step_size in the model constructor. Windows start at multiples of it, so step_size = steps per day leaves one origin per day [INFERRED].

- READ. Documentation of the argument. "step_size (int): step size between each window of temporal data." [neuralforecast/models/nhits.py L218](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/models/nhits.py#L218)
- INFERRED. unfold() starts windows at 0, step, 2 x step and so on, so a step of one day keeps the time of day fixed. `dimension=-1, size=window_size, step=self.step_size` [neuralforecast/common/_base_model.py L1342-L1344](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/common/_base_model.py#L1342-L1344)

**Default budget.** NHITS: 1000 steps, learning rate 1e-3 halved three times, batch of 32 series and 1024 windows. Across all 36 models: 1000 steps in 28, 5000 in 7 and 5 in TimeLLM; learning rate 1e-3 in 27 and 1e-4 in 9; constant in 28 [READ].

- READ. NHITS. `max_steps: int = 1000,` / `learning_rate: float = 1e-3,` / `num_lr_decays: int = 3,` / `batch_size: int = 32,` / `windows_batch_size: int = 1024,` [neuralforecast/models/nhits.py L266-L274](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/models/nhits.py#L266-L274)
- READ. Counts over the 36 constructors: max_steps 1000 (28 models), 5000 (7), 5 (1); learning_rate 1e-3 (27), 1e-4 (9); num_lr_decays -1, meaning constant (28), 3 (7), 0 (1); batch_size 32 (36); step_size 1 (36). [neuralforecast/models/](https://github.com/Nixtla/neuralforecast/tree/v3.4.1/neuralforecast/models)
- READ. Each decay halves the learning rate. `optimizer=optimizer, step_size=self.lr_decay_steps, gamma=0.5` [neuralforecast/common/_base_model.py L1083-L1085](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/common/_base_model.py#L1083-L1085)
- READ. Auto models try ten configurations by default. `config=None,` / `num_samples=10,` [neuralforecast/auto.py L912-L930](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/auto.py#L912-L930)

**Backtest tool.** cross_validation(): by default fits once before the first test window (refit=False); refit=True retrains for each window; use_fitted=True skips fitting [READ].

- READ. Default refit behaviour. "If False, the models and local temporal scalers are fitted once using the history before the first forecast, then reused for the remaining windows." [neuralforecast/core.py L2610-L2612](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/core.py#L2610-L2612)
- READ. Signature. `use_init_models: bool = False,` / `use_fitted: bool = False,` / `refit: Union[bool, int] = False,` [neuralforecast/core.py L2567-L2587](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/core.py#L2567-L2587)
- READ. The tutorial points out the difference from other libraries. "the default version of the `cross_validation` method in `neuralforecast` diverges from other libraries, where models are typically retrained at the start of each window." [nbs/docs/tutorials/cross_validation.ipynb L356](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/nbs/docs/tutorials/cross_validation.ipynb?plain=1#L356), [raw](https://raw.githubusercontent.com/Nixtla/neuralforecast/v3.4.1/nbs/docs/tutorials/cross_validation.ipynb)

**Can it score a fitted model on its training dates?** Yes, with use_fitted=True, documented as evaluating the already fitted model without retraining [READ]; no date check [INFERRED]. Also, weights from an earlier fit are kept unless use_init_models=True [READ], so fit() followed by cross_validation() starts from weights trained on the test windows [INFERRED].

- READ. Documentation of use_fitted. "Evaluate the already-fitted model on `df` without retraining (transfer-learning cross-validation)." [neuralforecast/core.py L2604-L2605](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/core.py#L2604-L2605)
- READ. A comment inside the code names the intended data. The public docstring does not say that they must be new. "When use_fitted=True we evaluate the already-fitted model on a new holdout `df` without retraining." [neuralforecast/core.py L2380-L2381](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/core.py#L2380-L2381)
- INFERRED. The checks for use_fitted concern the fit call, refit, use_init_models and prediction intervals. No date is compared. "`use_fitted=True` requires a model previously fitted with `fit`." [neuralforecast/core.py L2675-L2697](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/core.py#L2675-L2697)
- READ. Without a data frame the stored training data are used. "If None, a previously stored dataset is required." [neuralforecast/core.py L2594-L2595](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/core.py#L2594-L2595)
- READ. Earlier weights are kept by default. "If True, discards any previously fitted weights and reinitializes the models from the configs passed at `NeuralForecast(__init__)`. Use this to start cross-validation from scratch. Defaults to False." [neuralforecast/core.py L2601-L2603](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/core.py#L2601-L2603)
- READ. Fitting continues on the same model object. `model = self` / `trainer.fit(model, datamodule=datamodule)` [neuralforecast/common/_base_model.py L1027-L1030](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/common/_base_model.py#L1027-L1030)
- READ. Refitting inside cross_validation() does not reset the weights either. `self.fit(` / `df=train,` / `use_init_models=False,` [neuralforecast/core.py L2750-L2760](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/core.py#L2750-L2760)
- INFERRED. The official cross-validation guide reuses one NHITS object. Its third call trains up to step 600 (fold 4), and its fourth call then scores a fold that starts at step 551. Read from code, not executed. Auto models are rebuilt at each fit and are not affected. "fold 1: model is trained using time steps 0 to 550 and predicts 551 to 650 (h=100)" [nbs/docs/capabilities/cross_validation.ipynb L667](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/nbs/docs/capabilities/cross_validation.ipynb?plain=1#L667), [raw](https://raw.githubusercontent.com/Nixtla/neuralforecast/v3.4.1/nbs/docs/capabilities/cross_validation.ipynb)
- READ. The guide's third call, last fold. "fold 4: train on the first 600 steps, predict the next 100" [nbs/docs/capabilities/cross_validation.ipynb L599](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/nbs/docs/capabilities/cross_validation.ipynb?plain=1#L599), [raw](https://raw.githubusercontent.com/Nixtla/neuralforecast/v3.4.1/nbs/docs/capabilities/cross_validation.ipynb)

**Warning about that.** NOT FOUND for training dates. The only warning concerns discarding fitted weights [READ].

- NOT FOUND. No hit warns about scoring training dates (884 hits in 183 files; all except bare code identifiers read).
- READ. The only related run-time warning. "Deleting previously fitted models because `use_init_models=True` was passed; fitted weights will be discarded and models reinitialized" [neuralforecast/core.py L2354-L2357](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/core.py#L2354-L2357)

**In-sample forecasts.** predict_insample(). The guide names debugging, convergence checks and anomaly detection as uses, and does not say that in-sample errors are optimistic [READ].

- READ. Docstring. "`core.NeuralForecast`'s `predict_insample` uses stored fitted `models` to predict historic values of a time series from the stored dataframe." [neuralforecast/core.py L2803-L2804](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/neuralforecast/core.py#L2803-L2804)
- READ. First use named in the guide. "Debugging: producing insample predictions is useful for debugging purposes. For example, to check if the model is able to fit the train set." [nbs/docs/capabilities/predictInsample.ipynb L22](https://github.com/Nixtla/neuralforecast/blob/v3.4.1/nbs/docs/capabilities/predictInsample.ipynb?plain=1#L22)

### 10. mlforecast 1.1.0

PyPI release of 2026-07-10. Source: [Nixtla/mlforecast at tag v1.1.0](https://github.com/Nixtla/mlforecast/tree/v1.1.0), commit `a1609efddf8c`. MLForecast.fit, forecast_fitted_values, cross_validation.

**Default training windows.** Tabular rows. A row is one timestamp of one series with lagged values as features and the next value as target; all rows without missing values are used [READ].

- READ. Default strategy. "By default mlforecast uses the recursive strategy, i.e. a model is trained to predict the next value and if we're predicting several values we do it one at a time" [nbs/docs/how-to-guides/one_model_per_horizon.ipynb L29](https://github.com/Nixtla/mlforecast/blob/v1.1.0/nbs/docs/how-to-guides/one_model_per_horizon.ipynb?plain=1#L29)
- READ. Rows with missing values are dropped, all others are kept. `keep_rows = ~(feature_nulls | target_nulls)` / `target = target[keep_rows]` / `df = ufp.filter_with_mask(df, keep_rows)` [mlforecast/core.py L896-L911](https://github.com/Nixtla/mlforecast/blob/v1.1.0/mlforecast/core.py#L896-L911)

**Can one origin per day be fixed?** No option [READ]. Workaround: preprocess(), keep the rows of one time of day, fit_models() [INFERRED].

- INFERRED. The matrix can be filtered between the two calls. "Manually train models. Use this if you called `MLForecast.preprocess` beforehand." [mlforecast/forecast.py L467-L474](https://github.com/Nixtla/mlforecast/blob/v1.1.0/mlforecast/forecast.py#L467-L474)

**Default budget.** Not applicable: the user supplies the regressor [READ].

- READ. Constructor argument. "models (regressor or list of regressors): Models that will be trained and used to compute the forecasts." [mlforecast/forecast.py L154](https://github.com/Nixtla/mlforecast/blob/v1.1.0/mlforecast/forecast.py#L154)

**Backtest tool.** cross_validation(): refits for each window by default (refit=True); refit=False fits once, at the first window [READ].

- READ. Documentation of refit. "Retrain model for each cross validation window. If False, the models are trained at the beginning and then used to predict each window." [mlforecast/forecast.py L1765](https://github.com/Nixtla/mlforecast/blob/v1.1.0/mlforecast/forecast.py#L1765)

**Can it score a fitted model on its training dates?** No. It always fits at the first window, so it cannot take an already fitted model [READ].

- READ. The first window is always fitted. `should_fit = i_window == 0 or (refit > 0 and i_window % refit == 0)` / `self.fit(` [mlforecast/forecast.py L1796-L1805](https://github.com/Nixtla/mlforecast/blob/v1.1.0/mlforecast/forecast.py#L1796-L1805)

**Warning about that.** NOT FOUND, also not for in-sample forecasts.

- NOT FOUND. No hit concerns the accuracy of in-sample forecasts or scoring training dates (212 hits in 102 files; all except bare code identifiers read).

**In-sample forecasts.** fit(fitted=True) with forecast_fitted_values(); cross_validation_fitted_values(). No remark on what they may be used for [READ].

- READ. Argument of fit(). "Save in-sample predictions. Defaults to False." [mlforecast/forecast.py L1016](https://github.com/Nixtla/mlforecast/blob/v1.1.0/mlforecast/forecast.py#L1016)
- READ. forecast_fitted_values(). "Access in-sample predictions." [mlforecast/forecast.py L1173-L1180](https://github.com/Nixtla/mlforecast/blob/v1.1.0/mlforecast/forecast.py#L1173-L1180)
- READ. A tutorial plots them without comment. "Let us now visualize the fitted values of our models." [nbs/docs/tutorials/prediction_intervals_in_forecasting_models.ipynb L1818](https://github.com/Nixtla/mlforecast/blob/v1.1.0/nbs/docs/tutorials/prediction_intervals_in_forecasting_models.ipynb?plain=1#L1818)

### 11. skforecast 0.28.0

PyPI release of 2026-12-17. Source: [skforecast/skforecast at tag v0.28.0](https://github.com/skforecast/skforecast/tree/v0.28.0), commit `c75bd6ec9825`. ForecasterRecursive, backtesting_forecaster, TimeSeriesFold and the user guides.

**Default training windows.** Tabular rows. A row is one timestamp with its lagged values as features; every timestamp after the first window_size is used [READ].

- READ. Documentation of the training matrix. "a series of length `n` gives `n - window_size` rows." [docs/faq/how-forecasters-create-training-matrices.md L58](https://github.com/skforecast/skforecast/blob/v0.28.0/docs/faq/how-forecasters-create-training-matrices.md?plain=1#L58)
- READ. The code. `y_strided = np.lib.stride_tricks.sliding_window_view(y, self.window_size)[:-1]` [skforecast/recursive/_forecaster_recursive.py L665](https://github.com/skforecast/skforecast/blob/v0.28.0/skforecast/recursive/_forecaster_recursive.py#L665)

**Can one origin per day be fixed?** No option [READ]. Workaround: weight_func with zero weight for all other times of day [INFERRED].

- INFERRED. Weights may be zero, so rows of other times of day can be switched off. "Function that defines the individual weights for each sample based on the index. For example, a function that assigns a lower weight to certain dates." [skforecast/recursive/_forecaster_recursive.py L120-L124](https://github.com/skforecast/skforecast/blob/v0.28.0/skforecast/recursive/_forecaster_recursive.py#L120-L124)

**Default budget.** Not applicable: the user supplies the estimator [READ].

- READ. Docstring of ForecasterRecursive. "This class turns any estimator compatible with the scikit-learn API into a recursive autoregressive (multi-step) forecaster." [skforecast/recursive/_forecaster_recursive.py L70-L71](https://github.com/skforecast/skforecast/blob/v0.28.0/skforecast/recursive/_forecaster_recursive.py#L70-L71)

**Backtest tool.** backtesting_forecaster() with TimeSeriesFold: refit=False by default, so the model is trained once on initial_train_size [READ].

- READ. Default of TimeSeriesFold. `initial_train_size: int | str | pd.Timestamp | None = None,` / `refit: bool | int = False,` [skforecast/model_selection/_split.py L896-L906](https://github.com/skforecast/skforecast/blob/v0.28.0/skforecast/model_selection/_split.py#L896-L906)
- READ. The guide on the default strategy. "Backtesting without refit is a strategy where the **model is trained only once** and used sequentially without updating it, following the temporal order of the data." [docs/user_guides/backtesting.ipynb L28](https://github.com/skforecast/skforecast/blob/v0.28.0/docs/user_guides/backtesting.ipynb?plain=1#L28), [raw](https://raw.githubusercontent.com/skforecast/skforecast/v0.28.0/docs/user_guides/backtesting.ipynb)

**Can it score a fitted model on its training dates?** Yes, and documented. With initial_train_size=None and refit=False it scores the fitted model; the user guide has a section "Backtesting on training data" [READ].

- READ. The guide, section "Backtesting on training data". "This configuration enables backtesting on the same data that was used to train the model." [docs/user_guides/backtesting.ipynb L4619](https://github.com/skforecast/skforecast/blob/v0.28.0/docs/user_guides/backtesting.ipynb?plain=1#L4619), [raw](https://raw.githubusercontent.com/skforecast/skforecast/v0.28.0/docs/user_guides/backtesting.ipynb)
- READ. Its stated purpose. "Analyzing predictions on the training data or exploring the prediction matrices is crucial for assessing model performance and understanding areas for optimization. This process can help identify issues like overfitting or underfitting" [docs/user_guides/backtesting.ipynb L4617](https://github.com/skforecast/skforecast/blob/v0.28.0/docs/user_guides/backtesting.ipynb?plain=1#L4617), [raw](https://raw.githubusercontent.com/skforecast/skforecast/v0.28.0/docs/user_guides/backtesting.ipynb)
- READ. Docstring of backtesting_forecaster(). "If `forecaster` is already trained and `initial_train_size` is set to `None` in the TimeSeriesFold class, no initial train will be done and all data will be used to evaluate the model." [skforecast/model_selection/_validation.py L1136-L1138](https://github.com/skforecast/skforecast/blob/v0.28.0/skforecast/model_selection/_validation.py#L1136-L1138)
- READ. The checks concern only whether the model is fitted and whether refit is set. `if not forecaster.is_fitted:` / `if refit:` [skforecast/model_selection/_utils.py L645-L654](https://github.com/skforecast/skforecast/blob/v0.28.0/skforecast/model_selection/_utils.py#L645-L654)

**Warning about that.** NOT FOUND in the function or in that section. Other guides say that in-sample residuals are a poor estimate of new errors [READ].

- NOT FOUND. No caution in backtesting_forecaster(), TimeSeriesFold or the section on training data (2,883 hits in 913 files; read: all hits in model_selection and all hits of the strong terms in the documentation).
- READ. Conformal prediction guide. "The residuals of the training data (in-sample residuals) are not a good estimate of the errors on new data: the model has already seen these observations" [docs/user_guides/probabilistic-forecasting-conformal-prediction.ipynb L682](https://github.com/skforecast/skforecast/blob/v0.28.0/docs/user_guides/probabilistic-forecasting-conformal-prediction.ipynb?plain=1#L682), [raw](https://raw.githubusercontent.com/skforecast/skforecast/v0.28.0/docs/user_guides/probabilistic-forecasting-conformal-prediction.ipynb)
- READ. Overview of probabilistic forecasting. "The intervals must be evaluated on data not used to train the model." [docs/user_guides/probabilistic-forecasting-overview.md L135](https://github.com/skforecast/skforecast/blob/v0.28.0/docs/user_guides/probabilistic-forecasting-overview.md?plain=1#L135)
- READ. Foundation model guide, in a warning box titled Data Leakage. It concerns pre-training data. "As a result, the predictions may be more optimistic than what would be achieved in a real-world production environment with private or novel data." [docs/user_guides/foundation-forecasting-models.ipynb L3606](https://github.com/skforecast/skforecast/blob/v0.28.0/docs/user_guides/foundation-forecasting-models.ipynb?plain=1#L3606), [raw](https://raw.githubusercontent.com/skforecast/skforecast/v0.28.0/docs/user_guides/foundation-forecasting-models.ipynb)
- READ. Release notes of 0.28.0, on a fixed bug in ForecasterRnn. "each `fit` continued training from the previous one, so backtesting with refit depended on the previous folds and could give optimistic metrics" [docs/releases/releases.md L181](https://github.com/skforecast/skforecast/blob/v0.28.0/docs/releases/releases.md?plain=1#L181)

**In-sample forecasts.** The backtest above; fitted_values_ of statistical models. Three guides call in-sample predictions crucial for evaluating the accuracy of the model [READ].

- READ. ARIMA guide. The statistical models guide has the same sentence, the ETS guide a similar one. "**In-sample predictions** are crucial for evaluating the accuracy and effectiveness of the model." [docs/user_guides/forecasting-sarimax-arima.ipynb L5849](https://github.com/skforecast/skforecast/blob/v0.28.0/docs/user_guides/forecasting-sarimax-arima.ipynb?plain=1#L5849), [raw](https://raw.githubusercontent.com/skforecast/skforecast/v0.28.0/docs/user_guides/forecasting-sarimax-arima.ipynb)
- READ. ETS guide. "Predictions on the training data are crucial for **evaluating the accuracy** and effectiveness of the model." [docs/user_guides/forecasting-ets.ipynb L1187](https://github.com/skforecast/skforecast/blob/v0.28.0/docs/user_guides/forecasting-ets.ipynb?plain=1#L1187)

### 12. sktime 1.3.0

PyPI release of 2026-11-08. Source: [sktime/sktime at tag v1.3.0](https://github.com/sktime/sktime/tree/v1.3.0), commit `e5409fed396f`. make_reduction, evaluate, update_predict, predict_residuals and the wrappers for TimesFM, TTM, PatchTST and Hugging Face models.

**Default training windows.** Tabular rows in make_reduction: a row is one sliding window, and every window is used. The TimesFM, TTM, PatchTST and Hugging Face wrappers also train on every window [READ].

- READ. Docstring of make_reduction(). "During fitting, a sliding-window approach is used to first transform the time series into tabular or panel data, which is then used to fit a tabular or time-series regression estimator." [sktime/forecasting/compose/_reduce.py L1628-L1630](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/compose/_reduce.py#L1628-L1630)
- READ. Its example: 14 observations and a window of 9 give all five possible windows. "In the example the following 5 windows are created" [sktime/forecasting/compose/_reduce.py L1640-L1658](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/compose/_reduce.py#L1640-L1658)
- READ. TimesFM wrapper. `for start in range(len(series) - min_length + 1):` [sktime/forecasting/timesfm2.py L1042-L1043](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/timesfm2.py#L1042-L1043)
- READ. TTM wrapper: number of samples per series. `1, (self.n_timestamps - self.context_length - self.prediction_length + 1)` [sktime/forecasting/ttm.py L1637-L1639](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/ttm.py#L1637-L1639)
- READ. Hugging Face wrapper: number of samples. `return max(len(self.y) - self.seq_len - self.fh + 1, 0)` [sktime/forecasting/hf_transformers.py L660-L662](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/hf_transformers.py#L660-L662)
- READ. PatchTST wrapper: number of samples per series. `self.n_timestamps - self.context_length - self.prediction_length + 1` [sktime/forecasting/patch_tst.py L753-L755](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/patch_tst.py#L753-L755)

**Can one origin per day be fixed?** No option in make_reduction. Two model wrappers accept a training stride: NeuralForecastDilatedRNN (step_size) and ESRNNForecaster (stride), both 1 by default [READ].

- READ. Signature of make_reduction(): no stride. `strategy="recursive",` / `window_length=10,` / `pooling="local",` / `windows_identical=True,` [sktime/forecasting/compose/_reduce.py L1617-L1625](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/compose/_reduce.py#L1617-L1625)
- READ. Wrapper of the NeuralForecast dilated RNN. "step size between each window of temporal data" [sktime/forecasting/neuralforecast.py L1298-L1299](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/neuralforecast.py#L1298-L1299)
- READ. ES-RNN. `for i in range(0, length - self.window - self.pred_len + 1, self.stride):` [sktime/forecasting/es_rnn.py L27](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/es_rnn.py#L27)

**Default budget.** Not applicable to make_reduction: the user supplies the regressor. The foundation-model wrappers pass the user's training arguments on [READ].

- READ. TTM wrapper. `training_args = TrainingArguments(**self._training_args)` [sktime/forecasting/ttm.py L1122-L1123](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/ttm.py#L1122-L1123)

**Backtest tool.** evaluate(): refits for each window by default (strategy="refit"). update_predict(): plays a fitted forecaster through a series; update_params=True by default [READ].

- READ. Default of evaluate(). ""refit" = forecaster is refitted to each training window" [sktime/forecasting/model_evaluation/_functions.py L542-L549](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/model_evaluation/_functions.py#L542-L549)
- READ. Docstring of update_predict(). "Make predictions and update model iteratively over the test set." [sktime/forecasting/base/_base.py L1224-L1235](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/base/_base.py#L1224-L1235)
- READ. The tutorial names model evaluation as a use. "it is useful in playback, such as for simulations or model evaluation." [examples/01_forecasting.ipynb L3000](https://github.com/sktime/sktime/blob/v1.3.0/examples/01_forecasting.ipynb?plain=1#L3000), [raw](https://raw.githubusercontent.com/sktime/sktime/v1.3.0/examples/01_forecasting.ipynb)

**Can it score a fitted model on its training dates?** evaluate(): no, it clones and fits at the first fold [READ]. update_predict(update_params=False): yes, it starts before the first point of the series passed and compares no dates [INFERRED].

- READ. evaluate() fits a clone at the first fold. `if i == 0 or strategy == "refit":` / `forecaster = forecaster.clone()` / `forecaster.fit(y=y_train, X=X_train, fh=fh)` [sktime/forecasting/model_evaluation/_functions.py L245-L249](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/model_evaluation/_functions.py#L245-L249)
- READ. update_params in update_predict(). "If ``False``, only the cutoff is updated, model parameters (e.g., coefficients) are not updated." [sktime/forecasting/base/_base.py L1302-L1305](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/base/_base.py#L1302-L1305)
- INFERRED. The cutoff is moved to just before the series passed. With the training series, all scored dates are training dates. `set cutoff to time point before data` / `self_copy._set_cutoff(_shift(y_first_index, by=-1, return_index=True))` [sktime/forecasting/base/_base.py L2544-L2546](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/base/_base.py#L2544-L2546)

**Warning about that.** NOT FOUND for update_predict() or predict_residuals(). One splitter notes leakage for in-sample horizons, and a tutorial calls in-sample tuning scores over-optimistic [READ].

- NOT FOUND. No warning in update_predict() or predict_residuals() (1,442 hits in 1,522 files; read: all hits of the strong terms, and the in-sample passages in the documentation and forecasting code).
- READ. ForecastingHorizonSplitter. "For zero or negative relative forecasting horizons, the training set will contain time points that are later than some time points in the test set, leading to leakage - users should ensure this is intentional when requested." [sktime/split/fh.py L40-L42](https://github.com/sktime/sktime/blob/v1.3.0/sktime/split/fh.py#L40-L42)
- READ. Tutorial, on scores from tuning. "Using internal metric/loss values amounts to in-sample evaluation, which is over-optimistic." [examples/01b_forecasting_proba.ipynb L4284](https://github.com/sktime/sktime/blob/v1.3.0/examples/01b_forecasting_proba.ipynb?plain=1#L4284)

**In-sample forecasts.** Zero or negative forecasting horizons, and predict_residuals(), which uses the training data if no data are passed [READ].

- READ. Forecasting horizon. "Negative integers are interpreted as in-sample forecasting horizon values." [sktime/forecasting/base/_fh.py L213](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/base/_fh.py#L213)
- READ. predict_residuals(). "if no y is passed, the so far observed y is used" [sktime/forecasting/base/_base.py L1523-L1525](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/base/_base.py#L1523-L1525)
- READ. Forecasters made by make_reduction() do not support it. `"capability:insample": False,` [sktime/forecasting/compose/_reduce.py L235](https://github.com/sktime/sktime/blob/v1.3.0/sktime/forecasting/compose/_reduce.py#L235)

### 13. gluonts 0.17.0

PyPI release of 2026-07-31. Source: [awslabs/gluonts at tag v0.17.0](https://github.com/awslabs/gluonts/tree/v0.17.0), commit `99eb407d7dd8`. PyTorch estimators, instance samplers and evaluation functions.

**Default training windows.** Random origins: ExpectedNumInstanceSampler draws on average one random window per series in each pass over the data [READ].

- READ. The sampler. "Keeps track of the average time series length and adjusts the probability per time point such that on average `num_instances` training examples are generated per time series." [src/gluonts/transform/sampler.py L129-L133](https://github.com/awslabs/gluonts/blob/v0.17.0/src/gluonts/transform/sampler.py#L129-L133)
- READ. It is the default in DeepAR and the other PyTorch estimators (DeepNPTS draws more windows per series). `self.train_sampler = train_sampler or ExpectedNumInstanceSampler(` / `num_instances=1.0, min_future=prediction_length` [src/gluonts/torch/model/deepar/estimator.py L226-L228](https://github.com/awslabs/gluonts/blob/v0.17.0/src/gluonts/torch/model/deepar/estimator.py#L226-L228)
- READ. The random draw. `(indices,) = np.where(np.random.random_sample(window_size) < p)` [src/gluonts/transform/sampler.py L163-L164](https://github.com/awslabs/gluonts/blob/v0.17.0/src/gluonts/transform/sampler.py#L163-L164)

**Can one origin per day be fixed?** No built-in option. train_sampler accepts another sampler [READ]; one origin per day needs a sampler written by the user [INFERRED].

- READ. Constructor argument of DeepAR. "train_sampler Controls the sampling of windows during training." [src/gluonts/torch/model/deepar/estimator.py L139-L140](https://github.com/awslabs/gluonts/blob/v0.17.0/src/gluonts/torch/model/deepar/estimator.py#L139-L140)

**Default budget.** DeepAR: 100 epochs of 50 batches, batch 32, learning rate 1e-3, halved when the loss stops improving for 10 epochs [READ].

- READ. Learning rate, batch size and batches per epoch. `lr: float = 1e-3,` / `patience: int = 10,` / `batch_size: int = 32,` / `num_batches_per_epoch: int = 50,` [src/gluonts/torch/model/deepar/estimator.py L157-L173](https://github.com/awslabs/gluonts/blob/v0.17.0/src/gluonts/torch/model/deepar/estimator.py#L157-L173)
- READ. Epochs. `"max_epochs": 100,` [src/gluonts/torch/model/deepar/estimator.py L180-L183](https://github.com/awslabs/gluonts/blob/v0.17.0/src/gluonts/torch/model/deepar/estimator.py#L180-L183)
- READ. Schedule. `ReduceLROnPlateau(` / `factor=0.5,` / `patience=self.patience,` [src/gluonts/torch/model/deepar/lightning_module.py L118-L123](https://github.com/awslabs/gluonts/blob/v0.17.0/src/gluonts/torch/model/deepar/lightning_module.py#L118-L123)

**Backtest tool.** make_evaluation_predictions(), backtest_metrics(), evaluate_model(): take a trained predictor and never refit [READ].

- READ. make_evaluation_predictions(). "Returns predictions for the trailing prediction_length observations of the given time series, using the given predictor." [src/gluonts/evaluation/backtest.py L50-L51](https://github.com/awslabs/gluonts/blob/v0.17.0/src/gluonts/evaluation/backtest.py#L50-L51)
- READ. evaluate_model(). "Evaluate ``model`` when applied to ``test_data``, according to ``metrics``." [src/gluonts/model/evaluation.py L237-L249](https://github.com/awslabs/gluonts/blob/v0.17.0/src/gluonts/model/evaluation.py#L237-L249)

**Can it score a fitted model on its training dates?** Yes [INFERRED]. They score the last window, or the windows supplied, of whatever dataset is passed; no date is compared with the training range.

- INFERRED. The window is cut from the end of the dataset passed. With the training dataset this is its last training window. `_, test_template = split(dataset, offset=-window_length)` / `test_data = test_template.generate_instances(window_length)` [src/gluonts/evaluation/backtest.py L74-L76](https://github.com/awslabs/gluonts/blob/v0.17.0/src/gluonts/evaluation/backtest.py#L74-L76)

**Warning about that.** NOT FOUND. The documentation of split() notes that its test windows contain no training data [READ].

- NOT FOUND. No hit warns about scoring training dates (332 hits in 740 files; all except bare code identifiers read).
- READ. Nearest remark: windows from split(). "Each window will begin after the split point, and so will not contain any training data." [src/gluonts/dataset/split.py L59-L61](https://github.com/awslabs/gluonts/blob/v0.17.0/src/gluonts/dataset/split.py#L59-L61)

**In-sample forecasts.** NOT FOUND.

- NOT FOUND. No method or argument returns forecasts for training dates (same search).

### 14. prophet 1.6.0

PyPI release of 2026-12-10. Source: [facebook/prophet at tag v1.6.0](https://github.com/facebook/prophet/tree/v1.6.0), commit `bc14ac2f7a14`. Python package and documentation. GitHub now redirects this repository to meta/prophet.

**Default training windows.** Not applicable. A row is one timestamp in a regression on time features [READ]; training has no forecast origin [INFERRED].

- READ. All rows with a value are used. `history = df[df['y'].notnull()].copy()` [python/prophet/forecaster.py L1425](https://github.com/facebook/prophet/blob/v1.6.0/python/prophet/forecaster.py#L1425)
- READ. The likelihood has one term per row and no lagged inputs. `y ~ normal_id_glm(` / `X_sa,` / `trend .* (1 + X_sm * beta),` [python/stan/prophet.stan L136-L142](https://github.com/facebook/prophet/blob/v1.6.0/python/stan/prophet.stan#L136-L142)

**Can one origin per day be fixed?** Not applicable.

**Default budget.** Point estimate with L-BFGS, or Newton below 100 rows, up to 10,000 iterations; no batches or learning rate [READ].

- READ. Optimiser. `algorithm='Newton' if cast(float, data_list['T']) < 100 else 'LBFGS',` / `iter=int(1e4),` [python/prophet/models.py L166-L167](https://github.com/facebook/prophet/blob/v1.6.0/python/prophet/models.py#L166-L167)

**Backtest tool.** cross_validation(): refits a copy of the model at every cutoff, on data up to that cutoff [READ].

- READ. Documentation of cross-validation. "This is done by selecting cutoff points in the history, and for each of them fitting the model using data only up to that cutoff point." [docs/_docs/diagnostics.md L20](https://github.com/facebook/prophet/blob/v1.6.0/docs/_docs/diagnostics.md?plain=1#L20)

**Can it score a fitted model on its training dates?** No [READ]. In-sample values come only from predict().

- READ. Each cutoff gets a fresh fit. `m = prophet_copy(model, cutoff)` / `history_c = df[df['ds'] <= cutoff]` / `m.fit(history_c, **model.fit_kwargs)` [python/prophet/diagnostics.py L314-L322](https://github.com/facebook/prophet/blob/v1.6.0/python/prophet/diagnostics.py#L314-L322)

**Warning about that.** NOT FOUND for in-sample predictions.

- NOT FOUND. No hit concerns the accuracy of in-sample predictions (57 hits in 65 files, all read).

**In-sample forecasts.** predict() without data, and make_future_dataframe(), which includes the history by default. The quick start says this lets the user "evaluate in-sample fit" [READ].

- READ. Docstring of predict(). "If not provided, predictions are made on the history." [python/prophet/forecaster.py L1556-L1558](https://github.com/facebook/prophet/blob/v1.6.0/python/prophet/forecaster.py#L1556-L1558)
- READ. Quick start, Python. "If you pass in historical dates, it will provide an in-sample fit." [docs/_docs/quick_start.md L170](https://github.com/facebook/prophet/blob/v1.6.0/docs/_docs/quick_start.md?plain=1#L170)
- READ. Quick start, R. "By default it will also include the historical dates so we can evaluate in-sample fit." [docs/_docs/quick_start.md L326](https://github.com/facebook/prophet/blob/v1.6.0/docs/_docs/quick_start.md?plain=1#L326)
- READ. Default of make_future_dataframe(). `include_history: bool = True` [python/prophet/forecaster.py L2275-L2277](https://github.com/facebook/prophet/blob/v1.6.0/python/prophet/forecaster.py#L2275-L2277)

### 15. nixtla (TimeGPT client) 0.9.0

PyPI release of 2026-09-21. Source: [Nixtla/nixtla at tag v0.9.0](https://github.com/Nixtla/nixtla/tree/v0.9.0), commit `0da838ddad88`. Python client, API schema, documentation sources and tests. Training runs on the vendor's server, whose code is not public.

**Default training windows.** NOT FOUND. Windows are drawn on the server, and the documentation does not describe how.

- NOT FOUND. The most specific description in the documentation is this one. "the process of fine-tuning consists of performing a certain number of training iterations on your input data minimizing the forecasting error." [timegpt-docs/forecasting/fine-tuning/steps.mdx L16-L17](https://github.com/Nixtla/nixtla/blob/v0.9.0/timegpt-docs/forecasting/fine-tuning/steps.mdx?plain=1#L16-L17)

**Can one origin per day be fixed?** NOT FOUND. The request carries steps, depth, loss and model ID, but no window or stride field [READ].

- READ. Fine-tuning fields in the request. `"finetune_steps": finetune_steps,` / `"finetune_depth": finetune_depth,` / `"finetune_loss": finetune_loss,` / `"finetuned_model_id": finetuned_model_id,` [nixtla/_payloads.py L244-L247](https://github.com/Nixtla/nixtla/blob/v0.9.0/nixtla/_payloads.py#L244-L247)

**Default budget.** finetune(): 10 steps, depth 1 of 5. forecast() and cross_validation(): 0 steps, so zero-shot by default [READ]. Batch size, learning rate and schedule: NOT FOUND.

- READ. Defaults of finetune(). `finetune_steps: _NonNegativeInt = 10,` / `finetune_depth: _FinetuneDepth = 1,` / `finetune_loss: _Loss = "default",` [nixtla/nixtla_client.py L790-L792](https://github.com/Nixtla/nixtla/blob/v0.9.0/nixtla/nixtla_client.py#L790-L792)
- READ. Default of cross_validation(); the same in forecast(). `finetune_steps: _NonNegativeInt = 0,` [nixtla/nixtla_client.py L2308](https://github.com/Nixtla/nixtla/blob/v0.9.0/nixtla/nixtla_client.py#L2308)

**Backtest tool.** cross_validation(): one window by default. With finetune_steps > 0 it fine-tunes in every window by default (refit=True). finetuned_model_id uses a saved fine-tuned model [READ].

- READ. Documentation of refit. "Fine-tune the model in each window. If `False`, only fine-tunes on the first window. Only used if `finetune_steps` > 0. Defaults to True." [nixtla/nixtla_client.py L2385-L2388](https://github.com/Nixtla/nixtla/blob/v0.9.0/nixtla/nixtla_client.py#L2385-L2388)

**Can it score a fitted model on its training dates?** Yes, with finetuned_model_id [READ]. The client compares no dates [INFERRED]. The client's own integration test scores a window inside the fine-tuning data [INFERRED from the test's date arithmetic].

- READ. Saved models can be passed to cross_validation(). "You can now run an isolated fine-tuning process, save the model and use it afterwards in all of our methods, i.e. `forecast`, `cross_validation` and `detect_anomalies`." [CHANGELOG.md L46](https://github.com/Nixtla/nixtla/blob/v0.9.0/CHANGELOG.md?plain=1#L46)
- READ. The argument. "ID of previously fine-tuned model to use. Defaults to None." [nixtla/nixtla_client.py L2381-L2382](https://github.com/Nixtla/nixtla/blob/v0.9.0/nixtla/nixtla_client.py#L2381-L2382)
- READ. Integration test: fine-tune on the training part. `finetune_resp = custom_client.finetune(` / `ts_data_set1.train,` [nixtla_tests/nixtla_client/test_finetune_and_forecast.py L13-L17](https://github.com/Nixtla/nixtla/blob/v0.9.0/nixtla_tests/nixtla_client/test_finetune_and_forecast.py#L13-L17)
- READ. Integration test: score that model on two windows of the full series. `ts_data_set1.series,` / `n_windows=2,` / `finetuned_model_id=model_ids_object.model_id1,` / `error was reduced over 30% by finetuning` [nixtla_tests/nixtla_client/test_finetune_and_forecast.py L76-L94](https://github.com/Nixtla/nixtla/blob/v0.9.0/nixtla_tests/nixtla_client/test_finetune_and_forecast.py#L76-L94)
- INFERRED. The training part ends h days before the series does and the windows are h days apart, so the first of the two windows lies inside it. The data are synthetic, and this is a test rather than a published benchmark. `train_end = series["ds"].max() - h * pd.offsets.Day()` [nixtla_tests/conftest.py L219-L221](https://github.com/Nixtla/nixtla/blob/v0.9.0/nixtla_tests/conftest.py#L219-L221)

**Warning about that.** NOT FOUND in the client or the published documentation, apart from a general remark on overfitting. A draft page that is not published says to avoid data leakage [READ].

- NOT FOUND. No hit warns about scoring a fine-tuned model on training dates (248 hits in 293 files; all except bare code identifiers read).
- READ. Nearest remark in the published documentation. "more `finetune_steps` may lead to longer training times and could potentially lead to overfitting if not managed properly." [timegpt-docs/forecasting/fine-tuning/steps.mdx L103-L105](https://github.com/Nixtla/nixtla/blob/v0.9.0/timegpt-docs/forecasting/fine-tuning/steps.mdx?plain=1#L103-L105)
- READ. Draft page on validation. "Avoid data leakage by not including future data when training." [timegpt-docs/pending_content/tutorials-validation.mdx L87](https://github.com/Nixtla/nixtla/blob/v0.9.0/timegpt-docs/pending_content/tutorials-validation.mdx?plain=1#L87)
- READ. The site configuration excludes that folder. `"ignore": ["utils/**", "depracted-docs/**", "pending_content/**"],` [timegpt-docs/docs.json L27](https://github.com/Nixtla/nixtla/blob/v0.9.0/timegpt-docs/docs.json#L27)

**In-sample forecasts.** forecast(add_history=True). The current documentation only says that it returns fitted values. The older documentation notebooks recommend it for judging accuracy, one of them "on the training data" [READ].

- READ. Docstring of forecast(). The published API reference has the same sentence. "add_history (bool): Return fitted values of the model. Defaults to False." [nixtla/nixtla_client.py L1141-L1142](https://github.com/Nixtla/nixtla/blob/v0.9.0/nixtla/nixtla_client.py#L1141-L1142)
- READ. Bitcoin example, older notebook. "This can be useful for assessing the model's performance on the training data." [nbs/docs/use-cases/2_bitcoin_price_prediction.ipynb L574](https://github.com/Nixtla/nixtla/blob/v0.9.0/nbs/docs/use-cases/2_bitcoin_price_prediction.ipynb?plain=1#L574), [raw](https://raw.githubusercontent.com/Nixtla/nixtla/v0.9.0/nbs/docs/use-cases/2_bitcoin_price_prediction.ipynb)
- READ. The current version of that page drops the sentence and says: "The predictions here may appear accurate because they use recent data and update frequently, but the real test is forecasting future prices, not historical performance." [timegpt-docs/use_cases/bitcoin_price_prediction.mdx L192](https://github.com/Nixtla/nixtla/blob/v0.9.0/timegpt-docs/use_cases/bitcoin_price_prediction.mdx?plain=1#L192)
- READ. Validation tutorial, older notebook. "Generate in-sample forecasts to validate how `TimeGPT` would have performed in the past, providing insights into the model's accuracy." [nbs/docs/tutorials/080_validation.ipynb L26](https://github.com/Nixtla/nixtla/blob/v0.9.0/nbs/docs/tutorials/080_validation.ipynb?plain=1#L26)
- READ. Glossary, older notebook, on historical (in-sample) forecasts. "These forecasts are commonly used to evaluate the performance of forecasting models by comparing the predicted values against the actual values." [nbs/docs/getting-started/6_glossary.ipynb L64](https://github.com/Nixtla/nixtla/blob/v0.9.0/nbs/docs/getting-started/6_glossary.ipynb?plain=1#L64)
- READ. The notebooks in nbs/docs are the source of the first documentation site. `BASE_DIR="nbs/docs/"` [action_files/readme_com/create_readme_docs.sh L3](https://github.com/Nixtla/nixtla/blob/v0.9.0/action_files/readme_com/create_readme_docs.sh#L3)
- READ. Status of that site. "First version was hosted in readme.com and still visible there for reference." [timegpt-docs/README.md L5](https://github.com/Nixtla/nixtla/blob/v0.9.0/timegpt-docs/README.md?plain=1#L5)
- READ. finetune_steps is set to zero for these forecasts. Without a saved model they are therefore zero-shot, so not in-sample in the training sense [INFERRED]. `No finetuning for in-sample` / `payload["finetune_steps"] = 0` [nixtla/_preprocessing.py L919-L921](https://github.com/Nixtla/nixtla/blob/v0.9.0/nixtla/_preprocessing.py#L919-L921)

