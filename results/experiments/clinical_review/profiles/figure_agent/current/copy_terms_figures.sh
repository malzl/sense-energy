# Copy the relabelled panels into FOLDER/figures (only panels the article already uses).
set -e
ROOT=$(cd "$(dirname "$0")/../../../../../.." && pwd)
cd "$1/figures"
cp "$ROOT"/results/experiments/clinical_review/profiles/figure_agent/current/fig5_weather/out/{weather_temperature,weather_irradiance,weather_precipitation,weather_wind,weather_season,weather_inputs_key,weather_profiles_groups,forecast_places}.pdf .
cp "$ROOT"/results/experiments/clinical_review/profiles/figure_agent/current/geography/out/{places_national,places_temperature,places_power,places_key,geography_seasons,geography_distance}.pdf .
cp "$ROOT"/results/experiments/clinical_review/profiles/figure_agent/current/fig1/out/fig1b_coverage.pdf "$ROOT"/results/experiments/clinical_review/profiles/figure_agent/current/temperature/out/changes_four.pdf .
cp "$ROOT"/results/papers/clinical_forecasting/focused/figure_code/out/{weather_year,spatial_dependence,spatial_forecasts,coverage,weather_maps_hot,weather_maps_cold}.pdf .
