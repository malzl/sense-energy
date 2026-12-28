# Weekly forecasts for Ontario and Brazil

These programs reconstruct the inputs, observed demand and Chronos-2 forecasts for two public panels. They also prepare the same histories for PathFM. No observations, individual forecasts or model weights accompany the scripts.

## Data sources and terms

* The Independent Electricity System Operator (IESO) publishes the [Hourly Zonal Demand Report](https://reports-public.ieso.ca/public/DemandZonal/) for Ontario. Copyright © 2004–2026 Independent Electricity System Operator, all rights reserved. The [IESO Terms of Use](https://www.ieso.ca/terms-of-use) specify the notice required for reproductions. Download the source files directly from IESO.
* The Operador Nacional do Sistema Elétrico (ONS) publishes [Curva de Carga Horária](https://dados.ons.org.br/dataset/curva-carga) under Creative Commons Attribution (CC BY). The [ONS dictionary](https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/curva-carga-ho/DicionarioDados_CurvaCarga.pdf) defines the hourly mean power field. We combined six annual tables, separated the four subsystems, retained complete Monday to Sunday weeks and scaled each forecast and target by mean demand over the preceding 672 hours.

Both archives were retrieved on 17 December 2026. The annual files describe historical demand and can include revisions. The analysis assumes that preceding observations were available at each forecast origin. It cannot reconstruct publication delays or historical data vintages.

## Input preparation

Use a fresh CPython 3.13 environment. Run the following in this directory. The reference run used Linux, Python 3.13.13 and the CPU kernels of PyTorch 2.5.1+cu121. The installation example uses the corresponding CPU wheel. Differences between kernels can affect the final digits of forecasts.

~~~sh
set -eu
umask 077
WORK=$(mktemp -d)
echo "$WORK"
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install -r requirements.txt
mkdir "$WORK/raw" "$WORK/model"
(
    cd "$WORK/raw"
    curl -fsSL --retry 2 -O 'https://reports-public.ieso.ca/public/DemandZonal/PUB_DemandZonal_[2019-2025].csv'
    curl -fsSL --retry 2 -O 'https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/curva-carga-ho/CURVA_CARGA_[2020-2025].csv'
)
hf download amazon/chronos-2 config.json model.safetensors \
    --revision 29ec3766d36d6f73f0696f85560a422f50e8498c --local-dir "$WORK/model"
~~~

The scripts verify the SHA-256 digests of the annual files and both files from the [Chronos-2 release](https://huggingface.co/amazon/chronos-2/tree/29ec3766d36d6f73f0696f85560a422f50e8498c). A revised annual file will stop the run. Exact replication requires the cited release.

## Forecasts and checks

Once the inputs are local, the programs run offline on a CPU. To prepare only the raw histories and metadata, add `--contexts-only` to the forecast command and omit the checker. For a full run, execute both commands for each panel.

~~~sh
for panel in ontario brazil; do
    python -B "$panel.py" "$WORK/raw" "$WORK/model" "$WORK/$panel" --threads 4
    python -B "check_$panel.py" "$WORK/raw" "$WORK/$panel" --exact
done
~~~

The checker reconstructs each hour directly from the source reports. It verifies the complete histories, targets, dates, series, calendar blocks and all 28 source weeks for each forecast. The `--exact` option also checks every saved array against the supplied digests. Omit this option if the local numerical implementation produces different forecasts. Keep Python assertions enabled.

| Panel | Series | First complete Monday | 52 weeks for estimation | Test interval | Test Mondays | Test cases | Calendar blocks |
|---|---:|---|---|---|---:|---:|---:|
| Ontario | 9 | 7 Jan 2019 | 19 Aug 2019 to 16 Aug 2020 | 17 Aug 2020 to 28 Dec 2025 | 279 | 2,511 | 140 |
| Brazil | 4 | 6 Jan 2020 | 17 Aug 2020 to 15 Aug 2021 | 16 Aug 2021 to 28 Dec 2025 | 228 | 912 | 114 |

Ontario uses the [IESO market clock](https://ieso.ca/-/media/Files/IESO/Document-Library/engage/ca/ca-Introduction-to-the-Capacity-Auction.pdf#page=13) in Eastern Standard Time throughout the year. Hour 1 starts at midnight. We excluded aggregate columns and restricted the sample to zones with nonnegative readings before the test interval. Bruce had three negative readings. The remaining zones in row order are Northwest, Northeast, Ottawa, East, Toronto, Essa, Southwest, Niagara and West. The reports omit hour 1 on 1 May 2025. We excluded the week of 28 April 2025 as a target and as a source of past forecast errors. When this hour enters a later history, we use the reading exactly seven days earlier. The calendar retains the gap.

Brazil uses the recorded hourly clock in `din_instante`, without time conversion. We used `val_cargaenergiahomwmed` for subsystems N, NE, S and SE in that order. Each has 52,608 consecutive observations from 2020 to 2025, with no gaps or duplicate times.

1. Supply the previous 672 hourly readings from one series at a time. From the fifth Monday onwards, forecast the subsequent 168 hours with cross learning disabled. At each hour, sort the 28 quantiles at probabilities `(j + 0.5) / 28` for `j = 0, …, 27` and truncate negative predictions at zero.
2. For each completed forecast, subtract the median forecast from observed demand. Divide by the larger of the difference between the 25th and fourth sorted values and 1% of the mean demand before that forecast. At each hour, assign the current quantiles according to the ranks of those errors in the 28 most recent complete weeks of the same series. Break ties in chronological order.
3. Divide the forecasts and targets by the mean of the current 672 readings. The first 52 eligible weeks form the estimation sample. Every subsequent complete week enters the test sample. Completed test weeks can supply observations and errors for later origins.

The files follow series order and then calendar order. Each `chronos_PANEL_SPLIT_x.npz` holds normalized trajectories `h` of shape (cases, 28, 168) and targets `y` of shape (cases, 168). The corresponding `_other.npy` holds the past observations from the 28 complete weeks on the current scale. The metadata give series identifiers in `j` and `cluster`, signed days from the first test Monday in `day`, the 14 day calendar block in `b`, day of the week in `week` and the forecast date in `date`. Each `PANEL_SPLIT_contexts.npz` holds the original demand history, series and block.

## Optional comparison with PathFM

Follow the installation and model instructions in the companion `native` directory. For each panel, pass `"$WORK/$panel"` as the input directory to `sample_paths.py`. To verify the stored samples against the reference run, set `SAMPLES` to the resulting PathFM output directory and run the following command for each panel.

~~~sh
for panel in ontario brazil; do
    python -B "check_$panel.py" "$WORK/raw" "$WORK/$panel" \
        --pathfm "$SAMPLES" --fingerprints ../native/fingerprints.csv
done
~~~

This check compares hashes of the original histories, their float32 conversions and all raw PathFM draws. The reference hashes were calculated after inference. The published training sources in [PathFM, Appendix B.2](https://arxiv.org/pdf/2610.22358#page=17) and [Chronos-2, Appendix A](https://arxiv.org/pdf/2510.15821#page=20) do not name either operator. The listed [Electricity dataset](https://zenodo.org/records/4656140) comprises 370 customers between 2011 and 2014. The published lists cannot rule out indirect overlap with pretraining.

## Independent mathematical checks

These checks use synthetic arrays and need no data archive or model. The first uses only NumPy. The second uses SciPy for the independent linear programs and the companion implementation in `lift` for direct comparison.

~~~sh
python -B check_proofs.py
python -B check_joint.py --lift ../lift
~~~

`check_proofs.py` enumerates 2,401 four hour trajectories with integer readings from zero through six. The power bound is two and the energy bound is four. The program scans candidate limits in steps of 1/12. Each denominator in the partial sum formula divides 12. It verifies all 50 integer schedules and checks that the marginal gain probabilities identify the 50 masses on the integer discharge vectors. Elimination modulo the prime 101 establishes full column rank over the reals for this finite example. For integer limits from zero to four, the program compares the compatible set with 186 observed pairs of discharge vector and largest adjacent change. It also checks 12,770 choices of trajectory, fixed extremum and proposed limit, and 1,960 projections of empirical distributions with three equal weights.

`check_joint.py` uses random seed 62537 and horizons of two to nine hours. It enumerates both orientations of each adjacent pair and solves one linear program per orientation with HiGHS. Each program fixes the specified change at that pair and minimizes the largest absolute displacement of any reading. The 4,048 programs give 268 feasible and 170 infeasible target configurations. The independent radius formula and the minimum over programs agree within 1e-8. The implementation also passes the checks for all 240 feasible and 146 clipped targets within its policy of retaining zero original capacities. The remaining 52 configurations allow a positive proposed capacity for a saturated trajectory with original capacity zero. These test the mathematical formula only. Omit `--lift ../lift` for an independent comparison of the formula with the linear programs.
