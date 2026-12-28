# Grid imports after changes to heat supply

Six acute hospitals in five trusts have sufficiently consistent annual electricity totals, recorded peak demand and gas accounts in both financial years. The results describe these hospitals under specified changes to heat supply. They cannot establish how much capacity an individual connection requires or how much the NHS estate requires in total.

![Peak changes and capacity comparison](capacity.png)

**a** Points show the change in the maximum observed half-hourly import at each hospital, expressed as mean power over the interval. Open diamonds mark medians. **b** At four hospitals in three trusts, both the measured peak and the reported maximum were below the reported contracted capacity at unity power factor. For each hospital, the upper row shows 2024/25 and the lower row shows 2025/26. The dashed line marks the total contracted capacity. Both heating scenarios in panel b retire CHP. Storage can hold six hours at the maximum modelled heat load.

## What changes the peak?

| Change from observed imports | Median increase in 2024/25 (MW) | Median increase in 2025/26 (MW) | Hospitals newly above reported capacity, by year |
|---|---:|---:|---:|
| Retire combined heat and power (CHP) and replace its heat without extra grid imports | 0.43 | 0.26 | 2/4, 2/4 |
| Convert weather sensitive boiler heat to electricity and retain CHP | 1.52 | 1.26 | 4/4, 4/4 |
| Convert weather sensitive heat from boilers and CHP and retire CHP | 2.20 | 2.03 | 4/4, 4/4 |
| Lower heating requirement and retain CHP | 0.43 | 0.36 | 2/4, 1/4 |
| Lower heating requirement and retire CHP | 0.86 | 0.79 | 4/4, 3/4 |

Medians are over six paired differences. The retirement comparison includes the two hospitals without CHP, where the change is zero. At the four hospitals with CHP, the median increase from replacing electricity alone was 0.58 and 0.45 MW under constant output. The joint scenario also replaces weather sensitive heat that the CHP plants supplied. The two separate changes therefore need not add to the joint change.

At the four hospitals with usable capacity records, the joint scenario produces a median excess of 1.54 and 1.42 MW above the reported limit. The duration also varies. In 2025/26, the model exceeds the limit for 301 to about 2,400 observed hours across the four hospitals if CHP ran at its mean output. If we allow the loss of local electricity generation to be zero throughout, the range is 9 to 1,197 hours. This latter case deliberately favours capacity adequacy and ignores the known annual electricity output. At one hospital the result depends on a few cold days. The counts cover observed intervals only.

## Which records agree?

We multiply the cleaned half-hourly grid imports in kWh by two to obtain kW. We use the local meter clock and the corresponding UTC instants for the hourly ERA5 air temperature, which we interpolate to half-hours. Each financial year starts on 1 April. We require at least 90% observed imports, a ratio of annualised metered imports to annual ERIC electricity consumption of 0.65 to 1.5, and a recorded peak within 20% of the ERIC maximum. We require positive gas use, known CHP status and complete CHP accounts where applicable. These are exploratory criteria. Missing meter intervals do not enter the main peak comparison. A larger unobserved peak remains possible.

Five of the eleven acute hospitals fail the annual comparison in each year. ERIC electricity consumption can include local solar generation. We repeated the annual comparison with the sum of green tariff and other supplied electricity from the original returns. The same six hospitals qualified. Their annual ratios range from 1.00 to 1.09 and from 0.92 to 1.12 with this denominator. A tighter requirement of 95% meter coverage and a ratio of 0.8 to 1.2 with this denominator retains five hospitals in each year. The median joint increases are 2.87 and 1.94 MW. The composition changes across years. Separate results for the 23 and 20 other clinical or inpatient sites with matching records appear in [other_summary.csv](other_summary.csv).

The [2024/25](https://digital.nhs.uk/data-and-information/publications/statistical/estates-returns-information-collection/summary-page-and-dataset-for-eric-2024-25) and [2025/26](https://digital.nhs.uk/data-and-information/publications/statistical/estates-returns-information-collection/summary-page-and-dataset-for-eric-2025-26) NHS England Estates Returns Information Collection (ERIC) definition workbooks distinguish the maximum electrical demand in kW (S07_25) from contracted capacity in kVA (S07_26). Capacity is the sum across connections. Unity power factor converts each kVA to at most one kW. Two hospitals already exceeded this value in the meter records and cannot contribute a new crossing. Neither has CHP. At power factors of 0.95 and 0.80, respectively, four and two hospitals remain eligible and all exceed the threshold under the central joint scenario. Individual feeders, redundancy, reactive power and contractual changes are unknown. This comparison cannot determine whether network reinforcement is necessary.

## Heat and electricity accounts

We read the gas and CHP accounts from the ERIC site tables. Gas (S07_16) includes the gas consumed by CHP (S06_04). We subtract CHP gas before we apply an assumed boiler efficiency of 85%. We subtract rejected and exported heat from total thermal output. For electricity we subtract exports from net CHP output. All four matched CHP hospitals report zero exports, purchased CHP energy and other CHP fuels. The checks reject impossible fuel balances or generation above annual nameplate output.

1. The proxy for useful heat equals 0.85 times non-CHP gas plus useful CHP heat. Gas can also supply process loads. This proxy is an assumption, and the returns do not report the end use of each kWh.
2. The central scenario assigns 52.06% of this proxy to weather sensitive heat. This is the complement of the median constant share in the existing [gas analysis](../../estates/summary.json), which retained 36 of 39 meters with a daily regression coefficient of determination above 0.3. We allocate this portion in proportion to the positive difference between 15.5 °C and the local outdoor temperature. The central scenario retains another source of heat for all remaining loads. The full heat sensitivity spreads the residual evenly across the year. If CHP remains, only the boiler term enters the calculation.
3. For each air source heat pump, the coefficient of performance is 6.81 − 0.121 L + 0.000630 L². The lift L equals the 55 °C flow temperature minus outdoor temperature and is limited to 15–60 K. The curve comes from the [review by Staffell et al.](https://doi.org/10.1039/C2EE22653G) and describes domestic equipment. No site measurements establish this efficiency in a hospital. The lower case uses 30% of useful heat, a 75% boiler efficiency, mean daily temperature below 17 °C and 45 °C flow. The upper case uses 70%, 95%, half-hourly temperatures below 13.5 °C and 55 °C flow. These are stress tests, with no assigned probabilities. See the [complete comparison](acute_summary.csv).
4. We divide heat demand by the coefficient of performance at each half-hour. If CHP retires, we also replace its estimated local electricity output. We hold other loads, local solar electricity, weather and all non-electric services fixed. The central calculation uses annual CHP output divided by 8,760 hours. It does not imply continuous plant operation.

### How much does dispatch matter?

Let x be the measured grid import plus electricity for heat in each observed half-hour. Let C be the electrical rating of the plant in kW, G the annual generation used on site in kWh and n the number of unobserved intervals. We seek the smallest attainable observed peak M after the loss of CHP generation. We require M to be at least the largest x and the sum over observed intervals of min(C, M − x) to be at least max(0, 2G − nC). This permits the missing intervals to absorb as much generation as the rating allows. The largest possible observed peak is the maximum x plus min(C, 2G). We make no assumption about starts, maintenance or coupling of electrical and thermal output. These are mathematical limits under the stated constraints.

In the central joint scenario, the median increase ranges from 1.71 to 2.33 MW in 2024/25 and 1.57 to 2.45 MW in 2025/26 across admissible dispatch schedules. All four sites exceed the reported threshold even at the lower end. With retirement alone, no new crossing is inevitable. With the lower heating requirement and retirement, just two crossings in each year persist under every admissible schedule. These ranges condition on the modelled heat profile. They are separate from uncertainty about heat demand.

### What changes if we use metered gas?

Only two matched hospitals have gas streams that span both a training period and a later check. Gas data end during March 2025. Actual gas flows include CHP and cannot identify useful space heat. We therefore used two distinct checks.

* For the largest gas stream at each hospital, we estimated the daily response to heating degrees in 2023/24. At 15.5 °C, the equations explain 79% and 51% of the variation in complete daily gas observations in 2024/25 relative to the test mean. These figures concern gas use. An alternative fit from June 2023 through May 2024 implies that the temperature response accounts for 30–36% of the useful heat proxy across the two years, if it all comes from boilers. This is lower than the central 52%. It yields increases of 1.01 and 3.40 MW in 2024/25 and 0.96 and 1.82 MW in 2025/26 under constant lost CHP output. The later year uses the earlier response and later weather.
* To avoid a prescribed daily heat shape, we also subtracted the median gas reading at the same time of day on warm days in 2023/24 from each paired gas reading in 2024/25. Warm days have a mean temperature above 15.5 °C. With no added demand from lost CHP electricity, conversion of all positive differences at 85% efficiency exceeds reported capacity on 14 and 12 dates. Conversion of half the difference reduces this to zero and one half-hour. The readings cover 82% and 80% of all intervals. Some of these differences can reflect CHP operation and process loads. This check illustrates the dependence on end use.

In a separate transfer check, only two sites without CHP had enough complete gas days. A temperature profile reduced the median daily absolute error from 20.6% to 14.1% of mean gas demand when we fixed the total. The median ratio of modelled to observed maximum half-hourly gas use was 0.67. The data support a temperature response more clearly than the implied maximum. See [gas slopes](gas_slopes.csv), [paired measurements](gas_concurrent.csv), [alternative heat shares](matched_gas_sensitivity.csv) and [profile checks](gas_validation.csv).

### How much could thermal storage reduce the peak?

The model has perfect foresight, no heat losses, no limit on discharge beyond available heat, and a heat pump rated at maximum thermal load. A store of six hours holds six times the maximum heat demand in kW, expressed in kWh of heat. State of charge must end at its initial value. For each candidate import limit we compute the maximum heat that the heat pump can produce within that limit. The annual balance must be nonnegative and the largest cumulative deficit over any interval around the annual cycle cannot exceed the thermal capacity. We solve by bisection. We verified the storage and dispatch algorithms against 60 small linear programmes. The largest difference was below 0.000001 kW.

For storage only, we replace missing imports by the median for the same month, weekday and half-hour, with fallback to the same weekday and half-hour, then half-hour alone. Median savings relative to the same completed series with no storage were 0.73 and 0.66 MW for two hours and 0.86 and 0.88 MW for six hours. The latter requires median stores of 21.7 and 26.2 MWh of heat. Four of four sites remain above reported capacity in both years with six hours and constant CHP replacement. If we ignore all lost electricity and set unobserved base demand to zero, the counts fall to four and two. These figures quantify flexibility under ideal conditions. They do not establish feasible plant sizes or costs.

## Reproduction

Run these commands from the repository root with the original restricted meter, weather and estates files in place. The scripts use the existing site roster, annual comparison and heat model summary. They write new results in this directory.

~~~sh
A=results/experiments/clinical_review
.venv/bin/python -B "$A/electrification/heat_profiles.py"
.venv/bin/python -B "$A/electrification/scenarios.py"
.venv/bin/python -B "$A/electrification/stress.py"
.venv/bin/python -B "$A/electrification/observed_gas.py"
~~~

The [selection counts](screen.csv), [paired changes](acute.csv), [capacity comparisons](acute_capacity.csv), [hours above capacity](duration.csv), [storage calculations](storage.csv) and [storage sensitivity](tank_check.csv) are local analysis files. A year label of 2024 denotes April 2024 to March 2025. No names, coordinates or NHS site codes appear in the tables.
