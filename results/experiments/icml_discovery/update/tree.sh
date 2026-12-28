set -eu
cd "$(dirname "$0")"
fit_tree() {
 "$V" -Bu tree.py "$1" "$2" > "$RUN_CACHE/$1.trees" 2>&1 || { tail -8 "$RUN_CACHE/$1.trees"; return 1; }
 "$V" -Bu evaluate.py "$1" > "$RUN_CACHE/$1.eval" 2>&1 || { tail -8 "$RUN_CACHE/$1.eval"; return 1; }
 tail -2 "$RUN_CACHE/$1.eval"
}
fit_tree nhs 6 &
fit_tree electricity 6 &
(fit_tree redset 3 && fit_tree fev_entsoe_15T 3 && fit_tree fev_solar_with_weather_1H 3) &
(fit_tree fev_redset_15T 3 && fit_tree fev_redset_1H 3 && fit_tree fev_solar_with_weather_15T 3) &
wait
