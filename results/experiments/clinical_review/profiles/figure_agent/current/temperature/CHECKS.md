# Temperature forecasts before and after issue · return note

22 December 2026. Answers [the brief](../temperature_brief.md). Built on temporary copies of the live
article and supplement (SHA-256 in `proof/build_check.json`). The revision, the earlier panels and their
scripts are unchanged.

| Figure | Page (colour, `_grey`) | Vector panel | Source | Suggested caption |
|---|---|---|---|---|
| 1d | `proof/figure1_page` (article p. 3) | `out/fig1d_temperature.pdf` | `fig1d_temperature.py` | `captions/fig1d.tex` |
| Supplementary 2d | `proof/supp_figure2_page` (p. 10) | `out/temperature_crps_calendar.pdf` | `supp2d_temperature_crps.py` | `captions/supp2d.tex` |
| Supplementary 6b | `proof/supp_figure6_page` (p. 23) | `out/changes_four.pdf` | `supp6b_changes.py` | `captions/supp6b.tex` |

**To integrate:** copy the three PDFs to `revision/figures/`, change the three panel names and replace the
three caption paragraphs. `proof/main_proof.tex` and `proof/supplements_proof.tex` have exactly these
changes and nothing else. To rebuild, run the panel scripts, then `build_proof.py`.

## Figure 1d

- One temperature row, 19 mm high, 3 to 22 °C (limits from the plotted temperature columns only), so
  1.00 mm per °C. The panel is 52.6 mm high (was 56.4 mm); 0.4 mm stays free on the page.
- Mean widths match the brief, and both bands have positive width at all 672 + 336 half-hours.

| Interval | Central 50 % (°C) | Central 80 % (°C) |
|---|---:|---:|
| Before issue | 0.504 | 0.954 |
| First 24 hours | 0.477 | 0.901 |
| Last 24 hours | 2.389 | 4.473 |

- Before issue the 80 % band is 0.95 mm high on average (0.31 to 2.44 mm; mean 0.31 mm in the old row).
  It shows on both sides of the issue in colour and greyscale but stays thin on the steep morning and
  evening ramps. Nothing was widened, smoothed or centred.
- 15 runs before issue, each used from 08:00 UTC (leads 8 to 31.5 h); one run (30 April, 00:00 UTC) after.
- The control lies outside the central 80 % at 14 of the 336 later half-hours and never before issue.
- Fills are stronger than in c and e (80 % and 35 % tints of the same blue), so the 50 % and 80 % tones
  differ from those panels; d has its own key.
- The meter and visits rows are 0.7 and 0.8 mm shorter. Data, visits cut-off and time axis are unchanged.

## Supplementary Figure 2d

- `issued_minus_calendar` throughout: 461 site values, axis −7.2 to +1.6, no point cut off
  (−6.73 to +1.25). Site means equal the published estimates to 10⁻⁷. All six rows match the brief.
- Sites that improve: all days 77/77, moderate 77/77, cold 67/77, hot 71/77, cold spells 67/76, hot spells
  71/77.
- "middle range" is now "moderate days", the article's term. The key is gone; its space stays blank so that
  the x axis lines up with c.

## Supplementary Figure 6b

- Row `b=chronos_climatology_empirical` removed from both facets; four rows remain, same scales as before.
  The rows are spaced over the old height, so they no longer line up with the five rows of c.

| Comparison | Half-hourly total | Coincident peak |
|---|---:|---:|
| Temperature vs calendar | −0.58 [−0.71, −0.46] | −0.43 [−0.78, −0.08] |
| Past ranks vs common rank | −0.21 [−0.23, −0.19] | −2.14 [−2.77, −1.52] |
| Past ranks vs shuffled sites | −0.004 [−0.009, −0.0001] | −0.05 [−0.09, −0.02] |
| Site ridge vs direct ridge | +0.25 [+0.16, +0.34] | +1.47 [+0.82, +2.18] |

## Data handling

Plotted values of the example site stay in `../fig1/private/` (mode 600). The CSV files in `out/` hold
anonymous site values (2d) and trust averages (6b), without identifiers.
