set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run_again() {
  "$V" -Bu compare.py "$1" "$2" --refit > "$1/refit.log" 2>&1 || { tail -12 "$1/refit.log"; return 1; }
  tail -1 "$1/refit.log"
}
run_again nhs 12 &
run_again electricity 12 &
run_again fev_redset_15T 8 &
(
 t=fev_solar_with_weather_15T
 mkdir -p "$t"
 "$V" -Bu compare.py "$t" 4 > "$t/run.log" 2>&1 || { tail -12 "$t/run.log"; exit 1; }
 tail -1 "$t/run.log"
 "$V" -Bu ablate.py "$t" 4 > "$t/ablation.log" 2>&1 || { tail -12 "$t/ablation.log"; exit 1; }
 tail -1 "$t/ablation.log"
) &
wait
