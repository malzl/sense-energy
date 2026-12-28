set -eu
cd "$(dirname "$0")"
fit_task(){
 local log="$RUN_CACHE/$1_$2.repair"
 "$V" -Bu repair.py "$@" > "$log" 2>&1 || { tail -12 "$log";return 1; }
 tail -5 "$log"
}
fit_task archive nhs &
fit_task archive electricity &
fit_task local proenfo_gfc14 proenfo_gfc17 &
fit_task local proenfo_gfc12 &
fit_task local entsoe_1H ercot_1H &
fit_task chronos proenfo_gfc14 proenfo_gfc17 &
fit_task chronos ercot_1H entsoe_1H proenfo_gfc12 &
wait
