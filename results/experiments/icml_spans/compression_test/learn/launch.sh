set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")"
run_panel() {
 mkdir -p "$1"
 "$V" -Bu compare.py "$1" "$2" > "$1/run.log" 2>&1 || { tail -12 "$1/run.log"; return 1; }
 tail -1 "$1/run.log"
}
run_panel nhs 11 &
run_panel electricity 11 &
run_panel redset 4 &
run_panel fev_entsoe_15T 4 &
(run_panel fev_redset_15T 4 && run_panel fev_solar_with_weather_15T 4) &
(run_panel fev_redset_1H 2 && run_panel fev_solar_with_weather_1H 2) &
wait
