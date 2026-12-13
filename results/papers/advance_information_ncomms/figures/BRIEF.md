# Figure brief for the Nature Communications draft (read fully before you start)

## The paper
First SENSE paper: a classic simple-to-complex probabilistic forecasting paper on half-hourly grid
electricity import at 77 English NHS clinical sites in 18 trusts (Energy Systems Catapult SENSE
meters). The hospital data are the star: nobody has shown them before. Order of the Results:
(1) the hospital data, (2) what shapes demand, (3) the covariates, (4) forecast task and benchmark
ladder from simple rules to trained models to pretrained foundation models (up to Chronos-3 Large),
(5) value of covariates, (6) calendar, hierarchy and spatial structure, (7) where forecasts fail.
Target journal style: Nature Communications. Reader of the draft: a senior forecasting academic.
No retrofit recommendations, no causal claims beyond what a test supports.

## Where things are
- Paper folder: `results/papers/hospital_forecasting_ncomms/` (this folder is `figures/` in it).
- Shared helper: `figures/_paper.py` (import as `import _paper as P`): paths, `P.st` (the project
  style helper), `P.save`, `P.panel()` (77-site half-hourly import, wall-clock index),
  `P.site_table()`, `P.scores()`, `P.MODELS` (names, roles, markers, order), `P.ROLE_COLORS`,
  `P.USE_ORDER`/`P.USE_COLORS`, `P.LEADS`, `P.bank_holidays()`.
- All existing results with definitions, as plain text (97 briefing slides, macros expanded):
  `/tmp/claude-1018/s/666138716090/scratchpad/ms/deck_text.txt`. Read the slides of your topic
  first: they give the numbers, samples and definitions already agreed.
- Briefing figure scripts (how each number was computed; adapt the loading logic, not the look):
  `results/briefings/hospital_forecasting_deck/figures_*.py`; many wrote `*_data.csv` or
  `figure_*.csv` next to their results.
- Results: `results/experiments/hospital_forecast/main/` (benchmark), `results/experiments/drivers/`
  (rhythm, plant, activity, weather, estate), `results/experiments/weather_calibration/`.
- Project orientation: `HANDOFF.md` at the repository root (read only what you need).

## Binding figure rules
Read `/home/malzn/.claude/projects/-home-malzn-sense-energy/memory/figure-spec-master.md` and
follow it. In short:
- ONE plot per script, named `figNx_<name>.py` (N = figure, x = panel letter), in `figures/`.
  Each script: `import _paper as P`, draw with `P.st.style_axis`, `P.st.add_bottom_legend`, and end
  with `P.save(fig, "<figNx_name>", data=<DataFrame of the plotted values>)`. Runnable as
  `python figures/figNx_<name>.py` from the paper folder or the repository root.
- Only the specification sizes: `P.st.SINGLE_COLUMN` (3.5 x 2.8 in, default), `WIDE_SINGLE`,
  `DOUBLE_COLUMN`, `SQUARE`, `WIDE_SHORT` (7.2 x 2.6, full-width rows).
- No titles, no panel letters, no text boxes, no arrows or annotations, no numbers above bars, no
  bold. Legend below the axes, lower-case entries, only when the axes do not already say it.
- Colours by role from `_paper.py` (observed black, simple rules grey, trained models sky blue,
  foundation models blue; site-use colours; never rainbow). Fixed orders, never sorted by score.
- Units in every axis label; a percentage names its denominator; uncertainty type goes in the
  caption (95% intervals; say what was resampled).
- Plain words: "tree-based model" or "LightGBM", "Chronos-3 Large", "weekly persistence"; say
  "forecast" and "demand" or "grid import"; no internal file or script names in a figure.
- A script reads frozen result files. No model training, no forecasts, no GPU. If a panel would
  need a computation of more than about 15 minutes, do not run it: report what is missing.

## Assembly and preview
- Write `figN_float.tex` in the paper folder: one `figure` environment built with `\panelrow{...}`
  and `\panel[width]{letter}{pdf name}` (see `figures/panels.tex`): widths 0.455 (two in a row),
  0.32 (three in a row), 0.96 (a 7.2 in panel). At most three rows; figure plus caption must fit
  one A4 page (about 230 mm).
- Caption in Nature style: one bold sentence that states what the figure shows, then one sentence
  or two for each panel (what is plotted, units, sample sizes, how intervals were made). No
  results interpretation beyond what is plotted. End with `\label{fig:<short name>}`.
- Preview: copy `figures/preview_template.tex` to `preview_figN.tex` in the paper folder, point it
  at your float, build with `pdflatex -interaction=nonstopmode preview_figN.tex`, render the page
  with `/home/malzn/sense-energy/.venv/bin/python /tmp/claude-1018/s/666138716090/scratchpad/render.py <pdf> <outdir> 2`
  and LOOK at the PNG (Read tool). Fix overlaps, clipped labels, unreadable text (the 0.32 width
  shrinks an 8 pt label to about 5 pt: use it only for simple panels).

## Data rules
- Privacy: never print or save a site name, trust name, site code or postcode in a figure, caption
  or data file. Use the anonymous site index of `P.site_table()`. Map positions: round to 10 km and
  merge sites that share a point. Send nothing about sites to any outside service; you need no
  network.
- Time: the meter stamps are local wall-clock time stored with a UTC label. Use `P.wall_clock` (or
  `P.panel()`, which already applies it). Never `tz_convert` meter stamps. Convert true-UTC sources
  (ERA5, ECMWF) to Europe/London before joining. Briefing numbers computed with hours of the day
  before 2026-12-09 may be one hour late in summer: recompute hour-of-day statistics yourself and
  report any difference from the briefing text.
- The forecast scores were computed on the existing design and are used as they are.
- One site counts one meter twice (known issue): site-scaled quantities are unaffected; avoid
  kWh-pooled totals across sites, or say so.

## Machine rules
Shared machine. CPU only: prefix every Python run with
`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19`.
Interpreter: `/home/malzn/sense-energy/.venv/bin/python`. Never use `pkill -f`. Start no background
or scheduled job. Do not commit. Do not write outside the paper folder, except scratch files under
`/tmp/claude-1018/s/666138716090/scratchpad/ms/<your figure>/`. Do not edit the briefing deck,
`HANDOFF.md`, the memory folder, the older manuscript in `results/papers/hospital_forecasting/`, or
`figures/_paper.py` and `figures/panels.tex` (tell me if they need a change). Run
`/home/malzn/sense-energy/.venv/bin/ruff check` and `ruff format` on your scripts (line length as
the repository config).

## What to hand back
1. The files you wrote.
2. The float file content (panels and caption).
3. A table of every number a text author may quote from your panels: value, exact definition,
   sample, interval if any, source file. Include descriptive statistics you computed on the way.
4. Anything that disagrees with the briefing text, anything you could not do, and every choice a
   reader could question. Do not fill gaps with guesses.
