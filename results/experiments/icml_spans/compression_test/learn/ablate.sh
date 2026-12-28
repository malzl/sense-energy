set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")"
compare_profiles() {
  test -s "$1/selected.csv"
  "$V" -Bu ablate.py "$1" 6 > "$1/ablation.log" 2>&1 || { tail -14 "$1/ablation.log"; return 1; }
  tail -1 "$1/ablation.log"
}
compare_profiles nhs &
compare_profiles electricity &
(compare_profiles fev_redset_15T && compare_profiles redset) &
(compare_profiles fev_entsoe_15T && compare_profiles fev_redset_1H && compare_profiles fev_solar_with_weather_1H && compare_profiles fev_solar_with_weather_15T) &
wait
