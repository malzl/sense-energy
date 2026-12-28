set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(dirname "$0")"
fit_task() {
 "$V" -Bu train.py "$1" "$2" > "$RUN_CACHE/$1.log" 2>&1 || { tail -20 "$RUN_CACHE/$1.log"; return 1; }
 tail -1 "$RUN_CACHE/$1.log"
}
fit_task nhs 5 &
fit_task electricity 5 &
(fit_task redset 3 && fit_task fev_entsoe_15T 3 && fit_task fev_solar_with_weather_1H 3) &
(fit_task fev_redset_15T 3 && fit_task fev_redset_1H 3 && fit_task fev_solar_with_weather_15T 3) &
wait
