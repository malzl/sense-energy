set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")"
fit_endpoints() {
  mkdir -p "$1"
  "$V" -Bu endpoint.py "$1" 3 > "$1/endpoint.log" 2>&1 || { tail -14 "$1/endpoint.log"; return 1; }
  tail -1 "$1/endpoint.log"
}
fit_endpoints nhs &
fit_endpoints electricity &
(fit_endpoints redset && fit_endpoints fev_redset_15T && fit_endpoints fev_solar_with_weather_15T) &
(fit_endpoints fev_entsoe_15T && fit_endpoints fev_redset_1H && fit_endpoints fev_solar_with_weather_1H) &
wait
