"""Hypotheses on hospitals and their neighbourhoods, fixed on 27 December 2026, 20:07 UTC.

Written before any deprivation, census or fuel poverty value was joined to a hospital site. Changes after this time are
listed at the end of this docstring with a date and a reason.

Primary exposure (one, the same for every test): the Index of Multiple Deprivation 2025 score, mean of all LSOAs whose
population weighted centroid lies within 5 km of the site, weighted with the population (mid 2022), per standard
deviation across sites. Higher score = more deprived. If no centroid is within the radius, the nearest LSOA is used.

Discovery year: ERIC 2024/25. Controls: site type, size (with square and acute interaction), age, CHP, temperature
(heating degree days for heat) and the seven NHS regions. Trusts are the unit of inference: delete-one-trust jackknife,
t distribution with (trusts - 1) degrees of freedom, two-sided.

Confirmatory family (nine tests, Holm correction at 5 %)
  H1 electricity per m2 is higher in more deprived places            log, linear
  H2 heating fuel per m2 is higher                                   log, linear
  H3 overheating is reported more often (yes/no)                     logit
  H4 high and significant risk backlog per m2 is higher              Poisson pseudo-likelihood, cut at the 99th percentile
  H5 electrical failures are reported more often (yes/no)            logit; "Electrical systems" or "Power failure" is among
                                                                     the three incidents with most clinical impact
  H6 less spare electrical capacity: peak / capacity is higher       log, linear
  H7 larger increase of demand per deg C above 16 at metered sites   linear, 77 sites, controls: service, CHP
  H8 larger increase of demand per deg C below 12 at metered sites   linear, 77 sites, controls: service, CHP
  H9 more hot summer days (ERA5 daily maximum above 25 deg C,        linear, days per summer; one value per site, no
     June to August 2023 to 2025)                                    building controls, regions only

A result counts as a finding only if (1) Holm p < 0.05 in 2024/25, (2) the 95 % interval excludes zero with the same sign
in 2025/26, and (3) sites of the same trust show the same sign when compared with each other (trust fixed effects), with
an interval that excludes zero. (2) checks the return, not new hospitals: it is the same buildings one year later.
(3) removes everything a trust does the same way at all its sites, e.g. how it fills in the return. H7-H9 have no second
year; H7 and H8 use a split of the period (before and after 1 February 2025).

Sensitivity (reported, not used for decisions): own LSOA, 2 km, 10 km, exponential kernel of 3 km; with population
density as an additional control; without regions.

Exploratory family: H1-H6 outcomes against share of people aged 75 and over, bad or very bad health, fuel poverty,
households without central heating, overcrowded households, population density (all 5 km). Benjamini-Hochberg at 10 % in
2024/25, then the same two confirmations.

Expected power: about 1,700 sites of about 200 trusts for H1-H6; 77 sites of 18 trusts for H7-H8, which can only show very
large differences.

Changes after 20:07 UTC
  20:12  18 metered sites are not in the return used here. Their neighbourhood is taken from the position in the meter
         archive, so that H7 and H8 cover all 77 sites. No result was known.
  20:22  H9 came out with the opposite sign. Three follow-up checks were added in heat_hazard.py (single summers, distance to
         the coast, ERA5-Land and station readings). They were chosen after the result and count as checks only.
  20:28  Acute hospitals alone and all other sites alone added as versions of H1 to H6, after the results. Checks only.
  20:30  Two trusts (20 sites) report 5 and 12 times less heating fuel in 2024/25 than in 2025/26. H2 is repeated without
         them ("steady"). The primary test keeps them.
"""

EXPOSURE = "imd_5km"
CONFIRMATORY = {
    "H1": ("elec", "ols"),
    "H2": ("heat", "ols"),
    "H3": ("over", "logit"),
    "H4": ("backlog", "ppml"),
    "H5": ("failure", "logit"),
    "H6": ("load", "ols"),
}
EXPLORATORY = (
    "age75",
    "bad_health",
    "fuel_poverty",
    "no_central_heating",
    "overcrowded",
    "density",
)
SENSITIVITY = ("imd_own", "imd_2km", "imd_10km", "imd_kernel")
