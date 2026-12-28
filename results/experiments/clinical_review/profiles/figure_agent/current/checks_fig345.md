# Figures 3–5 · checks against the brief of 22 December 2026 (`README.md`)

Production note, outside the artwork: **Daily issue at 16:30 · layout proof**. The panels were re-rendered with `--cadence 24h` on 22 Dec. Every assertion passed, and each was checked in colour and greyscale. Numbers below were read from `data/24h/` and the local building table, not from the scripts.

## Definitions for the proof notes

- **Issues.** The daily issue is at 16:30 local time, with readings up to 16:30. The first issue is 31 Mar 2025 16:30 and the last 7 May 2026 16:30. There are 399 issues: the 403 test dates minus 4 clock-change dates.
- **Lead days.** Lead day k is the 24-hour window from 24(k−1)+0.5 h to 24k h after issue: day 1 is 0.5–24 h and day 7 is 144.5–168 h. Next-calendar-day scores are not used.
- **Errors per method.** Daily issue: 9,584,082. By day, from day 1 to day 7: 1,398,521, 1,391,478, 1,380,367, 1,369,399, 1,358,602, 1,348,026 and 1,337,689.
- **Six-hourly targets.** 1,596 issues and 38,237,341 errors per method. These are now asserted when `--cadence 6h` runs.
- **Shared issues.** The schedules share issues. Every file must carry first issue 2025-03-31T16:30, now asserted. Sample sizes are never added across schedules.
- **Pending data.** `data/6h/`, `data/12h/` and `rolling/private/figure_brief/6h/` do not exist yet. When they arrive, `read()` checks every row of every file for period=test, test_start=2025-04-01, test_end=2026-05-08 and refresh_hours. The building table is checked the same way.

## Figure 3 (integrated panels, reused)

| Requirement | Status |
|---|---|
| Panel sizes 86 × 90, 78 × 90 and 168 × 44 mm | ✓ measured. `integrated/figures/fig3*.pdf` are byte-identical to `../figure3/out`. |
| a: 00 UTC run of 30 Jun 2025 at +36 h. b: instant marked on all four traces, first 48 h | ✓ The `axvline(MAP_STEP)` is drawn on each of the four tracks. |
| b: 51-member median with 50% and 80% bands; 13 sites in 3 trusts | ✓ asserted in `fig3b_traces.py` |
| Map 28.955 °C vs trace 28.937 °C at the point | Trace 28.937 ✓ recomputed. Map: 28.954 by linear interpolation in lon/lat of the N640 median field, a 0.001 °C difference in method. The value is not in `../figure3/NOTES.md`, which records only 28.94; that proof is preserved, so it is recorded here. |
| Five negative rainfall increments logged | ✓ `../figure3/NOTES.md`, plus `out/fig3b_traces_negative_increments.csv` |
| c: 15 sites, 20 May–2 Jun 2024, stepped visits, half-hourly demand, own denominators, weekend shading, darker 27 May | ✓ asserted in `fig3c_visits.py` |
| Credits: ONS, OS, Natural Earth, ECMWF (“Contains ECMWF open data”, CC BY 4.0), Oxford Partnership | ✓ in `integrated/main.tex` captions (202, 212–214), the full acknowledgement at 532 and `../figure3/NOTES.md`. **Open:** the proof replaces captions with measured spaces, so the proof pages print no credits. See the remarks below. |

## Figure 4

| Requirement | Status |
|---|---|
| 168 × 58 top panel; three aligned 54 mm columns below | ✓ a 168 × 58. b, c and d 54 × 52, with identical axes boxes. |
| Four meter-only methods in fixed order, distinct styles | ✓ Previous week, Eight-week weighted mean, LightGBM, Chronos-3 Large. Each has its own colour, stroke and open or filled mark, and all stay distinct in greyscale. |
| a: seven points per method, fine lines, slender 95% CIs, direct labels at right, staggered marks | ✓ Stagger ±0.04 and ±0.12 day. Labels at least 2.6 mm apart. |
| Large 8.01 (7.75–8.28) → 10.98 (10.48–11.64) | ✓ |
| Check table (day 1, day 7, coverage, width) | ✓ All four rows match to two decimals (asserted). |
| b: `mae_pct`, no intervals, distinct strokes | ✓ |
| c: `week` rows; x width, y coverage; dashed 80% line; exact axis labels; no fitted line | ✓ “Width (% of mean demand)” and “Coverage (%)” |
| d: 103 levels per method; fine zero line; tails kept; range ≤ −11.4 pp | ✓ Levels 0.1–99.9%. Minimum −11.33 pp (eight-week weighted mean, near the 61% level). Axis runs from −12.5 to 3. |
| Old earlier-width panel retired | ✓ No Fig. 4 script draws it. `build_proof.py` replaces all benchmark rows. |

## Figure 5

| Requirement | Status |
|---|---|
| a–c: history-only Chronos-3 Large, first 24 elapsed hours | ✓ The building table's site mean (8.0086%) equals the day-1 mean in 4a (asserted). |
| a, b: 81 × 56 each; same x coordinates; log x for 62 measured sites; strip for the other 15 with identical deterministic offsets | ✓ Strip order is by normalised CRPS in both panels. |
| Log y in natural units, separate tick ranges; no trend line | ✓ kW 0.1–100; % 2–20 |
| ρ +0.885 (kW), −0.217 (%) | ✓ recomputed from the local table |
| Service marks and CHP encoding | ✓ Orange circle 11, ochre square 26, black triangle 40. CHP: ring = reported units (11), filled = reported zero (46), open = unknown (20). One key per encoding: service under a, CHP under b. |
| c: three facets, 168 × 47; IQR bars; detached bank-holiday point; dashed reference at the 4a day-1 mean | ✓ Reference at 8.01%. |
| c: Tue 9.06, Sun 5.28, bank holidays 11.88 over 11 dates | ✓ |
| d: seven stacks summing to 77; non-zero methods only; ties kept | ✓ Large 60 on day 1 and 41 on day 7. Base and Chronos-2 fill the rest; Chronos-2 takes one site on days 2–4. No ties. |
| d: median gaps 0.037 and 0.076 pp in the notes | ✓ `fig5/NOTES.md` |
| Public `_data.csv` aggregate only | ✓ Fig. 5a/b public files hold counts and ρ only; per-site values stay in `fig5/private`. |

## Changes made in this pass

- `_current_fig45.py`: `read()` now asserts the shared first issue on every file, and the last issue for 24h. Added `FIRST_ISSUE`, `ISSUES` and `ERRORS` (24h and 6h).
- `fig4/_fig4.py` and `fig4/fig4d_reliability.py`: the error-count checks now run for every cadence with a brief target, so the six-hourly count of 38,237,341 is asserted when it arrives.
- `fig5/_fig5ab.py`: the per-site files are now written with folder mode 700 and file mode 600, as in the other private folders; they were 775/664.
- `fig4/NOTES.md`: the new checks are recorded.
- No artwork changed.

## Remarks for the combined build (not in my files)

- **Credits on proof pages.** With captions replaced by measured spaces, the Fig. 3 credits print nowhere on its page. The full Oxford acknowledgement at `main.tex` 532 survives elsewhere in the article. The same applies to the ONS/OS credit in the old Fig. 2 caption. Suggestion: print the credit sentences verbatim inside `\ReserveCaption`, as the 21 Dec Fig. 2 proof did.
- **Fig. 3a dots.** The integrated caption (212) says the dots “mark the locations in Fig. 2b”. Under the new Fig. 2 plan that map is dropped. The 48 positions at 10 km match Fig. 1a, so the reference should become Fig. 1a.
- **Brief tables not re-extracted.** `brief_scores.py` writes in place to `data/<cadence>/` and the private building folder, so I did not re-run it. Its own assertions (399 anchors, 412 reliability rows, 32 figure rows, no identifier columns) and the values above agree with the tables.

## Text references to update (live draft untouched)

**`main.tex`**

- 162 and 431: “leads of 1, 2, 7 and 14 days” / “14 days ahead”. Now days 1–7.
- 221: “At 16:30 on Monday 6 October …” (the Fig. 1c week changed to Thu 30 Apr 2026) and “Figure \ref{fig:benchmark}a” (old fan).
- 225: `fig:benchmark` b, the old lead panel. 227: `fig:benchmark` d, the old per-site panel. 229: `fig:benchmark` c and “fourteen days ahead”, the old history-length panel, now retired.
- 306: “On Thursday in Fig. \ref{fig:benchmark}a”, the old fan.
- 234 onwards (`tab:benchmark`): rebuild from `data/24h/benchmark.csv`, then 6h; ten univariate methods.
- 263 / 268: the old benchmark caption. The measured space is reserved.
- 192 and 194 (`fig:sources` a, c): unchanged. 212: Fig. 2b → Fig. 1a.
- 274–288 → Fig. 6 and 383–391 → Fig. 7 (`fig:covariates`, `fig:trusts`), plus the `\DisplayNumber` lines 46–51, once Fig. 5 (`fig:errors`) is added.
- New text needed for Fig. 5a–d.

**`supplements.tex`**

- `\DisplayNumber` 49–52: same renumbering.
- 182 and 259: `fig:covariates` d → Fig. 6.
- 885: `fig:sources` a, b, unchanged.
- 889 onwards: the “Forecasts with all 103 quantiles” section cites the old 1,199,016-observation set; restate it for the 7-day daily table.
- 895: trust peaks, check after renumbering.
